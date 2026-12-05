"""Resilient multi-provider LLM gateway (Gemini -> Groq -> OpenRouter) with streaming & JSON support."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterator, Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

import httpx
from pydantic import BaseModel

from config.settings import SETTINGS

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class LLMGatewayError(Exception):
    """Base error raised by the multi-provider LLM gateway."""


class LLMProviderError(LLMGatewayError):
    """Raised when a single LLM provider call fails (rate limit, timeout, bad payload)."""

    def __init__(self, provider: str, detail: str) -> None:
        self.provider = provider
        self.detail = detail
        super().__init__(f"[{provider}] {detail}")


class AllLLMProvidersUnavailableError(LLMGatewayError):
    """Raised when no configured provider succeeded (triggers deterministic extractive fallback)."""


class LLMGenerationResult(BaseModel):
    """Metadata-wrapped LLM text generation result."""

    text: str
    provider_name: str
    model_name: str = ""


@runtime_checkable
class LLMProviderBackend(Protocol):
    """Protocol implemented by every LLM provider adapter (including test mocks)."""

    name: str
    model_name: str

    def is_configured(self) -> bool:
        """Return True when required credentials are present in memory/env."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        """Run a synchronous completion request and return generated text."""

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Iterator[str]:
        """Yield incremental text deltas for SSE streaming."""


def extract_json_payload(raw_text: str) -> str:
    """Strip markdown fences and isolate the outermost JSON object or array."""
    cleaned = raw_text.strip()
    fence_match = JSON_BLOCK_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    candidates = [idx for idx in (start_obj, start_arr) if idx != -1]
    if not candidates:
        return cleaned

    start = min(candidates)
    end_char = "}" if cleaned[start] == "{" else "]"
    end = cleaned.rfind(end_char)
    if end > start:
        return cleaned[start : end + 1]
    return cleaned


class GeminiProvider:
    """Primary free/low-cost LLM adapter via official google-genai SDK."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.model_name = model_name or SETTINGS.gemini_model

    def _get_api_key(self) -> str:
        key = self._explicit_api_key if self._explicit_api_key is not None else os.getenv("GEMINI_API_KEY", "")
        return key.strip()

    def is_configured(self) -> bool:
        return bool(self._get_api_key())

    def _build_client_and_config(
        self,
        system_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> tuple[Any, Any]:
        from google import genai
        from google.genai import types

        key = self._get_api_key()
        if not key:
            raise LLMProviderError(self.name, "Missing GEMINI_API_KEY")

        client = genai.Client(api_key=key)
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"
        config = types.GenerateContentConfig(**cfg_kwargs)
        return client, config

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        try:
            client, config = self._build_client_and_config(
                system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(self.name, exc.__class__.__name__) from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise LLMProviderError(self.name, "Empty response text")
        return text

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Iterator[str]:
        try:
            client, config = self._build_client_and_config(
                system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
            )
            stream_iter = client.models.generate_content_stream(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
            for chunk in stream_iter:
                delta = getattr(chunk, "text", None)
                if delta:
                    yield delta
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(self.name, exc.__class__.__name__) from exc


class GroqProvider:
    """Fast LPU fallback adapter via official groq SDK."""

    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.model_name = model_name or SETTINGS.groq_model
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else SETTINGS.rag_llm_timeout_seconds
        )

    def _get_api_key(self) -> str:
        key = self._explicit_api_key if self._explicit_api_key is not None else os.getenv("GROQ_API_KEY", "")
        return key.strip()

    def is_configured(self) -> bool:
        return bool(self._get_api_key())

    def _build_client(self) -> Any:
        from groq import Groq

        key = self._get_api_key()
        if not key:
            raise LLMProviderError(self.name, "Missing GROQ_API_KEY")
        return Groq(api_key=key, timeout=self.timeout_seconds, max_retries=0)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        try:
            client = self._build_client()
            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(**kwargs)
            content = (response.choices[0].message.content or "").strip()
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(self.name, exc.__class__.__name__) from exc

        if not content:
            raise LLMProviderError(self.name, "Empty response text")
        return content

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Iterator[str]:
        try:
            client = self._build_client()
            response_stream = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in response_stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0].delta, "content", None)
                if delta:
                    yield delta
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(self.name, exc.__class__.__name__) from exc


class OpenRouterProvider:
    """Secondary fallback adapter over OpenRouter's OpenAI-compatible HTTP API."""

    name = "openrouter"
    endpoint = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.model_name = model_name or SETTINGS.openrouter_model
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else SETTINGS.rag_llm_timeout_seconds
        )

    def _get_api_key(self) -> str:
        key = (
            self._explicit_api_key
            if self._explicit_api_key is not None
            else os.getenv("OPENROUTER_API_KEY", "")
        )
        return key.strip()

    def is_configured(self) -> bool:
        return bool(self._get_api_key())

    def _headers(self) -> dict[str, str]:
        key = self._get_api_key()
        if not key:
            raise LLMProviderError(self.name, "Missing OPENROUTER_API_KEY")
        return {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://studysync.local",
            "X-Title": "StudySync Tutor AI",
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        headers = self._headers()
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(self.endpoint, headers=headers, json=payload)
                if json_mode and resp.status_code == 400:
                    payload.pop("response_format", None)
                    resp = client.post(self.endpoint, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = (data["choices"][0]["message"]["content"] or "").strip()
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(self.name, exc.__class__.__name__) from exc

        if not text:
            raise LLMProviderError(self.name, "Empty response text")
        return text

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Iterator[str]:
        headers = self._headers()
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                with client.stream("POST", self.endpoint, headers=headers, json=payload) as resp:
                    resp.raise_for_status()
                    for raw_line in resp.iter_lines():
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = (choices[0].get("delta") or {}).get("content")
                        if delta:
                            yield delta
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(self.name, exc.__class__.__name__) from exc


class LLMGateway:
    """Ordered fallback gateway trying Gemini -> Groq -> OpenRouter safely."""

    def __init__(self, providers: Sequence[LLMProviderBackend] | None = None) -> None:
        self.providers: list[LLMProviderBackend] = (
            list(providers)
            if providers is not None
            else [GeminiProvider(), GroqProvider(), OpenRouterProvider()]
        )

    def active_providers(self) -> list[LLMProviderBackend]:
        """Return providers whose credentials are configured."""
        return [provider for provider in self.providers if provider.is_configured()]

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMGenerationResult:
        """Generate completion text using the first succeeding configured provider."""
        configured = self.active_providers()
        if not configured:
            raise AllLLMProvidersUnavailableError("No LLM providers configured.")

        errors: list[str] = []
        for provider in configured:
            try:
                text = provider.generate(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                ).strip()
                if not text:
                    raise LLMProviderError(provider.name, "Empty output")
                return LLMGenerationResult(
                    text=text,
                    provider_name=provider.name,
                    model_name=getattr(provider, "model_name", ""),
                )
            except Exception as exc:
                logger.warning(
                    "LLM provider '%s' failed (%s); falling back.",
                    provider.name,
                    exc.__class__.__name__,
                )
                errors.append(f"{provider.name}:{exc.__class__.__name__}")

        raise AllLLMProvidersUnavailableError(
            f"All LLM providers failed: {', '.join(errors)}"
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1600,
    ) -> tuple[TModel, str]:
        """Generate and validate structured JSON against a Pydantic schema across fallbacks."""
        configured = self.active_providers()
        if not configured:
            raise AllLLMProvidersUnavailableError("No LLM providers configured.")

        errors: list[str] = []
        for provider in configured:
            try:
                raw_text = provider.generate(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=True,
                )
                json_text = extract_json_payload(raw_text)
                parsed = schema.model_validate_json(json_text)
                return parsed, provider.name
            except Exception as exc:
                logger.warning(
                    "Structured JSON from provider '%s' failed (%s); falling back.",
                    provider.name,
                    exc.__class__.__name__,
                )
                errors.append(f"{provider.name}:{exc.__class__.__name__}")

        raise AllLLMProvidersUnavailableError(
            f"All LLM providers failed JSON generation: {', '.join(errors)}"
        )

    def stream_tokens(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Iterator[tuple[str, str]]:
        """Stream (provider_name, text_delta) with automatic fallback before first emitted token."""
        configured = self.active_providers()
        if not configured:
            raise AllLLMProvidersUnavailableError("No LLM providers configured.")

        errors: list[str] = []
        for provider in configured:
            emitted_any = False
            try:
                for delta in provider.stream(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    if delta:
                        emitted_any = True
                        yield provider.name, delta
                if emitted_any:
                    return
                raise LLMProviderError(provider.name, "Stream completed with zero tokens")
            except Exception as exc:
                if emitted_any:
                    logger.warning(
                        "LLM provider '%s' interrupted mid-stream (%s).",
                        provider.name,
                        exc.__class__.__name__,
                    )
                    return
                logger.warning(
                    "LLM stream provider '%s' failed before first token (%s); falling back.",
                    provider.name,
                    exc.__class__.__name__,
                )
                errors.append(f"{provider.name}:{exc.__class__.__name__}")

        raise AllLLMProvidersUnavailableError(
            f"All LLM providers failed streaming: {', '.join(errors)}"
        )
