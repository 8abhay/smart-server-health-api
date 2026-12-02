"""LLM provider access layer.

Provider-specific HTTP details are isolated in this module. The rest of the
application depends only on the ``LLMClient`` protocol, so another provider can
be added by implementing ``complete`` without changing the diagnostic logic or
the API layer.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol

import httpx

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMError(Exception):
    """Base class for LLM failures.

    Messages are written to be safe for server logs. They never contain the API
    key and are never returned to API clients.
    """


class LLMConfigurationError(LLMError):
    """The LLM is not configured, for example because the API key is missing."""


class LLMTimeoutError(LLMError):
    """The LLM request exceeded the configured timeout."""


class LLMConnectionError(LLMError):
    """The LLM provider could not be reached."""


class LLMRateLimitError(LLMError):
    """The LLM provider rate limit was exceeded."""


class LLMProviderError(LLMError):
    """The provider returned an HTTP error or an unexpected response shape."""


class LLMClient(Protocol):
    """Interface every LLM provider adapter must implement."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the raw text content of the model's reply."""
        ...


class GroqChatClient:
    """Minimal Groq chat-completions client built on httpx."""

    def __init__(
        self,
        api_key: Optional[str],
        model: str,
        timeout: float,
        transport: Optional[httpx.BaseTransport] = None,
        url: str = GROQ_CHAT_COMPLETIONS_URL,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._transport = transport
        self._url = url

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request and return the reply text.

        Raises:
            LLMConfigurationError: If no API key is configured.
            LLMTimeoutError, LLMConnectionError, LLMRateLimitError,
            LLMProviderError: For the corresponding transport or provider failures.
        """
        if not self._api_key:
            raise LLMConfigurationError("LLM_API_KEY is not configured.")

        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 300,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as http:
                response = http.post(self._url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("LLM request timed out.") from exc
        except httpx.TransportError as exc:
            raise LLMConnectionError("Could not connect to the LLM provider.") from exc

        return self._extract_content(response)

    @staticmethod
    def _extract_content(response: httpx.Response) -> str:
        """Pull the message text out of a chat-completions response."""
        if response.status_code == 429:
            raise LLMRateLimitError("LLM provider rate limit exceeded.")
        if response.status_code >= 400:
            raise LLMProviderError(
                f"LLM provider returned HTTP {response.status_code}."
            )

        try:
            body: Any = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                "LLM provider returned an unexpected response shape."
            ) from exc

        if not isinstance(content, str):
            raise LLMProviderError("LLM provider returned non-text content.")
        return content
