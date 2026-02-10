from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import tweepy


class TweetServiceError(RuntimeError):
    """Raised when a Tweet operation fails."""


@dataclass(frozen=True)
class TweepyCredentials:
    """OAuth credentials required by Tweepy client APIs."""

    consumer_key: str
    consumer_secret: str
    access_token: str
    access_token_secret: str
    bearer_token: str

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "TweepyCredentials":
        source = env or os.environ

        def _require(name: str) -> str:
            value = source.get(name)
            if not value:
                raise TweetServiceError(f"Missing required environment variable: {name}")
            return value

        return cls(
            consumer_key=_require("CONSUMER_KEY"),
            consumer_secret=_require("CONSUMER_SECRET"),
            access_token=_require("ACCESS_KEY"),
            access_token_secret=_require("ACCESS_SECRET"),
            bearer_token=_require("BEARER_TOKEN"),
        )


@dataclass(frozen=True)
class TweetHistoryItem:
    """Normalized tweet history item for downstream use."""

    tweet_id: str
    text: str
    created_at: Optional[datetime]
    conversation_id: Optional[str]
    lang: Optional[str]


class TweepyTweetService:
    """Reusable Tweet service built on Tweepy v2 (and v1.1 for media upload)."""

    def __init__(self, credentials: TweepyCredentials, *, user_auth: bool = True):
        self._user_auth = user_auth
        self._client = tweepy.Client(
            bearer_token=credentials.bearer_token,
            access_token=credentials.access_token,
            access_token_secret=credentials.access_token_secret,
            consumer_key=credentials.consumer_key,
            consumer_secret=credentials.consumer_secret,
            wait_on_rate_limit=True,
        )

        # Tweepy still uses v1.1 media upload for attachment IDs.
        oauth = tweepy.OAuth1UserHandler(
            credentials.consumer_key,
            credentials.consumer_secret,
            credentials.access_token,
            credentials.access_token_secret,
        )
        self._v1_api = tweepy.API(oauth)

    @classmethod
    def from_env(cls) -> "TweepyTweetService":
        return cls(TweepyCredentials.from_env())

    def create_tweet(
        self,
        text: Optional[str] = None,
        *,
        in_reply_to_tweet_id: Optional[str] = None,
        community_id: Optional[str] = None,
        quote_tweet_id: Optional[str] = None,
        media_paths: Optional[Sequence[str]] = None,
        reply_settings: Optional[str] = None,
    ) -> str:
        """
        Create a tweet and return its tweet ID.

        Community tweets are created by passing ``community_id``.
        """
        normalized_text = self._normalize_text(text)
        media_ids = self._upload_media(media_paths)

        if normalized_text is None and not media_ids and quote_tweet_id is None:
            raise ValueError("Provide text, media_paths, or quote_tweet_id to create a tweet")

        try:
            response = self._client.create_tweet(
                text=normalized_text,
                in_reply_to_tweet_id=in_reply_to_tweet_id,
                community_id=community_id,
                quote_tweet_id=quote_tweet_id,
                media_ids=media_ids or None,
                reply_settings=reply_settings,
                user_auth=self._user_auth,
            )
        except tweepy.TweepyException as exc:
            raise TweetServiceError(f"Failed to create tweet: {exc}") from exc

        tweet_id = self._extract_tweet_id(response)
        if not tweet_id:
            raise TweetServiceError("X API did not return a tweet id")

        return tweet_id

    def tweet_to_community(
        self,
        community_id: str,
        text: str,
        *,
        media_paths: Optional[Sequence[str]] = None,
        in_reply_to_tweet_id: Optional[str] = None,
    ) -> str:
        """Create a tweet in a community and return its tweet ID."""
        if not community_id or not community_id.strip():
            raise ValueError("community_id is required")

        return self.create_tweet(
            text=text,
            community_id=community_id.strip(),
            media_paths=media_paths,
            in_reply_to_tweet_id=in_reply_to_tweet_id,
        )

    def retweet(self, tweet_id: str) -> bool:
        """Retweet the target tweet ID."""
        if not tweet_id or not str(tweet_id).strip():
            raise ValueError("tweet_id is required")

        try:
            response = self._client.retweet(str(tweet_id).strip(), user_auth=self._user_auth)
        except tweepy.TweepyException as exc:
            raise TweetServiceError(f"Failed to retweet tweet {tweet_id}: {exc}") from exc

        return bool(getattr(response, "data", {}).get("retweeted"))

    def comment_and_repost(
        self,
        tweet_id: str,
        comment_text: Optional[str] = None,
        *,
        media_paths: Optional[Sequence[str]] = None,
    ) -> dict[str, object]:
        """
        Repost a tweet with optional comment.

        - If comment_text is provided: creates a quote tweet.
        - If comment_text is empty/None: performs a native retweet.
        """
        if not tweet_id or not str(tweet_id).strip():
            raise ValueError("tweet_id is required")

        normalized_comment = self._normalize_text(comment_text)
        clean_tweet_id = str(tweet_id).strip()

        if normalized_comment is None and not media_paths:
            return {
                "mode": "retweet",
                "tweet_id": clean_tweet_id,
                "retweeted": self.retweet(clean_tweet_id),
            }

        quote_tweet_id = self.create_tweet(
            text=normalized_comment,
            quote_tweet_id=clean_tweet_id,
            media_paths=media_paths,
        )
        return {
            "mode": "quote_tweet",
            "source_tweet_id": clean_tweet_id,
            "quote_tweet_id": quote_tweet_id,
        }

    def delete_tweet(self, tweet_id: str) -> bool:
        """Delete a tweet by ID."""
        if not tweet_id or not str(tweet_id).strip():
            raise ValueError("tweet_id is required")

        try:
            response = self._client.delete_tweet(str(tweet_id).strip(), user_auth=self._user_auth)
        except tweepy.TweepyException as exc:
            raise TweetServiceError(f"Failed to delete tweet {tweet_id}: {exc}") from exc

        return bool(getattr(response, "data", {}).get("deleted"))

    def get_tweet_history(
        self,
        *,
        user_id: Optional[str] = None,
        max_results: int = 50,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        exclude: Optional[Iterable[str]] = None,
    ) -> list[TweetHistoryItem]:
        """
        Fetch tweet history for a user timeline.

        Args:
            user_id: Target user ID. If omitted, uses authenticated user.
            max_results: Number of tweets to return.
            start_time/end_time: UTC datetime filters.
            exclude: Optional values from {"replies", "retweets"}.
            :param user_id:
            :param max_results:
            :param start_time:
            :param exclude:
            :param end_time:
        """
        if max_results <= 0:
            raise ValueError("max_results must be > 0")
        if start_time and end_time and start_time > end_time:
            raise ValueError("start_time must be earlier than or equal to end_time")

        resolved_user_id = user_id or self.get_authenticated_user_id()
        exclude_list = self._normalize_exclude(exclude)
        paginator = tweepy.Paginator(
            self._client.get_users_tweets,
            id=resolved_user_id,
            user_auth=self._user_auth,
            max_results=min(max_results, 100),
            start_time=self._to_rfc3339(start_time),
            end_time=self._to_rfc3339(end_time),
            exclude=exclude_list or None,
            tweet_fields=["created_at", "conversation_id", "lang"],
        )

        history: list[TweetHistoryItem] = []
        try:
            for tweet in paginator.flatten(limit=max_results):
                history.append(
                    TweetHistoryItem(
                        tweet_id=str(tweet.id),
                        text=tweet.text,
                        created_at=getattr(tweet, "created_at", None),
                        conversation_id=(
                            str(tweet.conversation_id)
                            if getattr(tweet, "conversation_id", None) is not None
                            else None
                        ),
                        lang=getattr(tweet, "lang", None),
                    )
                )
        except tweepy.TweepyException as exc:
            raise TweetServiceError(f"Failed to fetch tweet history for user {resolved_user_id}: {exc}") from exc

        return history

    def get_authenticated_user_id(self) -> str:
        """Resolve and return the authenticated user's ID."""
        try:
            response = self._client.get_me(user_auth=self._user_auth, user_fields=["id"])
        except tweepy.TweepyException as exc:
            raise TweetServiceError(f"Failed to fetch authenticated user: {exc}") from exc

        user = getattr(response, "data", None)
        if not user or getattr(user, "id", None) is None:
            raise TweetServiceError("X API did not return authenticated user id")

        return str(user.id)

    def _upload_media(self, media_paths: Optional[Sequence[str]]) -> list[str]:
        if not media_paths:
            return []

        media_ids: list[str] = []
        for raw_path in media_paths:
            if not raw_path or not str(raw_path).strip():
                raise ValueError("media_paths contains an empty path")

            media_path = Path(raw_path).expanduser()
            if not media_path.is_file():
                raise FileNotFoundError(f"Media file not found: {media_path}")

            try:
                media = self._v1_api.media_upload(filename=str(media_path))
            except tweepy.TweepyException as exc:
                raise TweetServiceError(f"Failed to upload media file {media_path}: {exc}") from exc

            media_id = getattr(media, "media_id_string", None)
            if not media_id:
                media_id = str(getattr(media, "media_id", ""))
            if not media_id:
                raise TweetServiceError(f"X API did not return media id for {media_path}")

            media_ids.append(media_id)

        return media_ids

    @staticmethod
    def _extract_tweet_id(response: object) -> Optional[str]:
        data = getattr(response, "data", None)
        if isinstance(data, dict):
            tweet_id = data.get("id")
            return str(tweet_id) if tweet_id is not None else None
        return None

    @staticmethod
    def _normalize_text(text: Optional[str]) -> Optional[str]:
        if text is None:
            return None
        normalized = text.strip()
        return normalized or None

    @staticmethod
    def _to_rfc3339(value: Optional[datetime]) -> Optional[str]:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        else:
            value = value.astimezone(timezone.utc)
        return value.isoformat().replace("+00:00", "Z")

    @staticmethod
    def _normalize_exclude(exclude: Optional[Iterable[str]]) -> list[str]:
        if not exclude:
            return []

        allowed = {"replies", "retweets"}
        normalized = [item.strip() for item in exclude if item and item.strip()]
        invalid = [item for item in normalized if item not in allowed]
        if invalid:
            raise ValueError(f"exclude contains unsupported values: {invalid}")
        return normalized


def build_tweet_service_from_env() -> TweepyTweetService:
    """Convenience factory for apps that initialize from environment variables."""
    return TweepyTweetService.from_env()
