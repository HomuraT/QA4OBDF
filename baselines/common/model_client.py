from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
from openai import OpenAI

try:
    from src.config.api_and_models import get_api_configuration
except ModuleNotFoundError:
    def get_api_configuration(model_name: str, exclude_params: list[str] | None = None) -> dict[str, Any]:
        raise ModuleNotFoundError(
            "Missing src/config/api_and_models.py. "
            "Copy src/config/api_and_models.py.sample to src/config/api_and_models.py "
            "and configure your API key and base_url first."
        )


@dataclass(frozen=True)
class ModelResponse:
    content: str
    usage: dict[str, Any]
    latency_seconds: float
    model_config: str
    model: str
    base_url: str
    http_status: int
    request_body: dict[str, Any]
    response: dict[str, Any]
    finish_reason: str | None = None
    # Provider-side reasoning trace when the model/relay returns it as a separate
    # field (Claude `-thinking` ids and DeepSeek expose `message.reasoning_content`;
    # it is NOT part of `content` and is often uncounted in usage.reasoning_tokens).
    reasoning_content: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "reasoning_content": self.reasoning_content,
            "usage": self.usage,
            "latency_seconds": self.latency_seconds,
            "model_config": self.model_config,
            "model": self.model,
            "http_status": self.http_status,
            "request_body": self.request_body,
            "response": self.response,
            "finish_reason": self.finish_reason,
        }


@dataclass(frozen=True)
class EmbeddingResponse:
    embeddings: list[list[float]]
    usage: dict[str, Any]
    latency_seconds: float
    model_config: str
    model: str
    base_url: str
    http_status: int
    request_params: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "embeddings": self.embeddings,
            "usage": self.usage,
            "latency_seconds": self.latency_seconds,
            "model_config": self.model_config,
            "model": self.model,
            "http_status": self.http_status,
            "request_params": self.request_params,
        }


class OpenAIChatModelClient:
    def __init__(
        self,
        model_config: str,
        *,
        transport: httpx.BaseTransport | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> None:
        self.model_config = model_config
        self.config = get_api_configuration(model_config)
        if timeout is not None:
            # Larger context windows (e.g. thinking models on a 64k server) can take
            # well over the default 300s; allow callers to extend the per-request timeout.
            self.config["timeout"] = timeout
        self.base_url = self.config["base_url"].rstrip("/")
        self.model = self.config["model"]
        # No default max_tokens: omitting it lets the server use all remaining
        # context (max_model_len - prompt_tokens) for the completion, instead of a
        # fixed output cap that truncates long (e.g. thinking) responses. Callers
        # that genuinely want a cap pass max_tokens explicitly.
        self.request_params = {
            "temperature": 0,
        }
        self.request_params.update(self.config.get("params") or {})
        if max_tokens is not None:
            self.request_params["max_tokens"] = max_tokens
        self._transport = transport

    def metadata(self) -> dict[str, Any]:
        cfg = get_api_configuration(self.model_config, exclude_params=["api_key"])
        return {
            "model_config": self.model_config,
            "model": self.model,
            "base_url": self.base_url,
            "request_params": dict(self.request_params),
            "configuration": cfg,
        }

    def complete(
        self,
        prompt: str,
        *,
        stop: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        request_params = dict(self.request_params)
        if stop is not None:
            request_params["stop"] = stop
        if max_tokens is not None:
            request_params["max_tokens"] = max_tokens
        request_body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            **request_params,
        }

        started = time.monotonic()
        openai_base_url = self.base_url if self.base_url.endswith("/v1") else self.base_url + "/v1"
        with httpx.Client(
            timeout=httpx.Timeout(self.config["timeout"]),
            trust_env=False,
            transport=self._transport,
        ) as http_client:
            client = OpenAI(
                api_key=str(self.config.get("api_key") or "sk-"),
                base_url=openai_base_url,
                http_client=http_client,
            )
            try:
                raw_response = client.chat.completions.with_raw_response.create(**request_body)
                parsed_response = raw_response.parse()
            except Exception as exc:
                setattr(exc, "request_body", request_body)
                status_code = getattr(exc, "status_code", None)
                response = getattr(exc, "response", None)
                if status_code is None and response is not None:
                    status_code = getattr(response, "status_code", None)
                setattr(exc, "http_status", status_code)
                raise
            finally:
                client.close()

        response_data = parsed_response.model_dump(mode="json")
        choice = response_data["choices"][0]
        message = choice.get("message") or {}

        return ModelResponse(
            content=message.get("content") or "",
            reasoning_content=message.get("reasoning_content") or None,
            usage=response_data.get("usage") or {},
            latency_seconds=round(time.monotonic() - started, 4),
            model_config=self.model_config,
            model=self.model,
            base_url=self.base_url,
            http_status=raw_response.status_code,
            request_body=request_body,
            response=response_data,
            finish_reason=choice.get("finish_reason"),
        )


class OpenAIEmbeddingModelClient:
    def __init__(
        self,
        model_config: str,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model_config = model_config
        self.config = get_api_configuration(model_config)
        self.base_url = self.config["base_url"].rstrip("/")
        self.model = self.config["model"]
        self.request_params = dict(self.config.get("params") or {})
        self._transport = transport

    def metadata(self) -> dict[str, Any]:
        cfg = get_api_configuration(self.model_config, exclude_params=["api_key"])
        return {
            "model_config": self.model_config,
            "model": self.model,
            "base_url": self.base_url,
            "request_params": dict(self.request_params),
            "configuration": cfg,
        }

    def embed(self, texts: list[str]) -> EmbeddingResponse:
        payload = {
            "model": self.model,
            "input": texts,
            **self.request_params,
        }

        started = time.monotonic()
        with httpx.Client(
            timeout=httpx.Timeout(self.config["timeout"]),
            trust_env=False,
            transport=self._transport,
        ) as client:
            openai_base_url = self.base_url if self.base_url.endswith("/v1") else self.base_url + "/v1"
            headers = {}
            api_key = self.config.get("api_key")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            response = client.post(openai_base_url + "/embeddings", json=payload, headers=headers)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                message = f"{exc}; response_body={response.text}"
                raise httpx.HTTPStatusError(message, request=exc.request, response=exc.response) from exc
            data = response.json()

        items = sorted(data.get("data") or [], key=lambda item: item.get("index", 0))
        embeddings = [item["embedding"] for item in items]

        return EmbeddingResponse(
            embeddings=embeddings,
            usage=data.get("usage") or {},
            latency_seconds=round(time.monotonic() - started, 4),
            model_config=self.model_config,
            model=self.model,
            base_url=self.base_url,
            http_status=response.status_code,
            request_params=dict(self.request_params),
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts).embeddings
