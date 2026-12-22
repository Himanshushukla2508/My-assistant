"""Talking to the local language model through Ollama.

Everything that calls the model goes through `OllamaLLM`, so model options,
error messages and the "thinking off" switch live in one place.

Tests replace it with a fake object that has the same two methods:
- chat(messages, tools)        -> LLMReply (text and/or tool calls)
- structured(messages, schema) -> a filled-in Pydantic object
"""

import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from assistant.config import Settings, get_settings
from assistant.errors import LLMError

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class ToolCall:
    """The model asking us to run one tool with some arguments."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMReply:
    """What the model answered: text, tool requests, or both."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    """The two things the rest of the app needs from a language model."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMReply:
        """Send a conversation; get text back, or requests to run tools."""
        ...

    def structured(
        self, messages: list[dict[str, Any]], schema: type[T], temperature: float = 0.0
    ) -> T:
        """Get an answer that fills the given Pydantic model."""
        ...


def clean_text(text: str | None) -> str:
    """Remove hidden reasoning blocks some models add, and surrounding spaces."""
    return _THINK_BLOCK.sub("", text or "").strip()


def _json_part(text: str) -> str:
    """Take the {...} part of a reply, in case the model wrapped it in other text."""
    text = _CODE_FENCE.sub("", text.strip())
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def _model_available(wanted: str, installed: list[str]) -> bool:
    """Is the model installed? "qwen3" and "qwen3:latest" count as the same model."""
    if wanted in installed:
        return True
    if ":" not in wanted:
        return f"{wanted}:latest" in installed
    if wanted.endswith(":latest"):
        return wanted[: -len(":latest")] in installed
    return False


def _with_schema_hint(messages: list[dict[str, Any]], schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Add the JSON schema to the system message. Small models follow it better."""
    hint = "Respond only with JSON that matches this schema: " + json.dumps(schema, separators=(",", ":"))
    result = [dict(m) for m in messages]
    for message in result:
        if message.get("role") == "system":
            message["content"] = f"{message.get('content', '')}\n\n{hint}"
            return result
    return [{"role": "system", "content": hint}, *result]


class OllamaLLM:
    """The real language model, running in the Ollama app on this computer."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Connect to Ollama (the connection opens on the first request)."""
        import httpx  # installed together with the ollama package
        import ollama

        self.settings = settings or get_settings()
        self._ollama = ollama
        self._httpx = httpx
        self.client = ollama.Client(host=self.settings.ollama_host, timeout=self.settings.llm_timeout)
        # Qwen3 "thinks" silently before answering, which is slow on a small GPU.
        # We ask it not to. Models without that feature get the request without it.
        self._send_think = self.settings.disable_thinking

    @property
    def model(self) -> str:
        """Name of the chat model, for example "qwen3:4b"."""
        return self.settings.chat_model

    # ------------------------------------------------------------------ requests

    def _request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        fmt: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> Any:
        """Send one request to Ollama and turn every known problem into a clear LLMError.

        If the model or the installed `ollama` package does not understand the
        "think" switch, the request is sent once more without it.
        """
        options = {
            "num_ctx": self.settings.num_ctx,
            "temperature": self.settings.temperature if temperature is None else temperature,
        }
        for _attempt in range(2):
            kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "options": options}
            if tools:
                kwargs["tools"] = tools
            if fmt is not None:
                kwargs["format"] = fmt
            if self._send_think:
                kwargs["think"] = False
            try:
                return self.client.chat(**kwargs)
            except TypeError as exc:
                if self._send_think and "think" in str(exc):
                    log.warning("The installed 'ollama' package is too old for the think option. "
                                "Upgrade it with: pip install -U ollama")
                    self._send_think = False
                    continue
                raise
            except self._ollama.ResponseError as exc:
                detail = str(getattr(exc, "error", "") or exc)
                if self._send_think and "think" in detail.lower():
                    log.info("Model %s does not support the think option; continuing without it.", self.model)
                    self._send_think = False
                    continue
                if getattr(exc, "status_code", None) == 404 or "not found" in detail.lower():
                    raise LLMError(
                        f"The model '{self.model}' is not installed in Ollama. Run:  ollama pull {self.model}"
                    ) from exc
                raise LLMError(f"Ollama returned an error: {detail}") from exc
            except self._httpx.TimeoutException as exc:
                raise LLMError(
                    "The model took too long to answer. Try again, use a smaller model, "
                    "or raise ASSISTANT_LLM_TIMEOUT in .env."
                ) from exc
            except (ConnectionError, self._httpx.NetworkError) as exc:
                raise LLMError(
                    f"Cannot reach Ollama at {self.settings.ollama_host}. "
                    "Start the Ollama app (or run 'ollama serve') and try again."
                ) from exc
        raise LLMError("Ollama could not answer this request.")

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMReply:
        """Send a conversation; get text back, or requests to run tools."""
        response = self._request(messages, tools=tools, temperature=temperature)
        message = response.message
        calls: list[ToolCall] = []
        for tool_call in message.tool_calls or []:
            arguments: Any = tool_call.function.arguments
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            calls.append(ToolCall(name=tool_call.function.name, arguments=dict(arguments or {})))
        return LLMReply(content=clean_text(message.content), tool_calls=calls)

    def structured(
        self, messages: list[dict[str, Any]], schema: type[T], temperature: float = 0.0
    ) -> T:
        """Ask for an answer that fills a Pydantic model (Ollama "structured output")."""
        json_schema = schema.model_json_schema()
        prompt = _with_schema_hint(messages, json_schema)
        last_error = ""
        for _attempt in range(2):
            response = self._request(prompt, fmt=json_schema, temperature=temperature)
            raw = _json_part(clean_text(response.message.content))
            try:
                return schema.model_validate_json(raw)
            except ValidationError as exc:
                last_error = str(exc)
                log.warning("Model returned invalid %s JSON: %s", schema.__name__, last_error[:300])
                prompt = [
                    *_with_schema_hint(messages, json_schema),
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "That JSON was not valid: "
                     f"{last_error[:400]}\nReply again with only valid JSON that matches the schema."},
                ]
        raise LLMError("The model did not return a valid answer. Please try again.")

    # ------------------------------------------------------------------ health

    def list_models(self) -> list[str]:
        """Names of the models installed in Ollama."""
        try:
            response = self.client.list()
        except (ConnectionError, self._httpx.HTTPError) as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.settings.ollama_host}. "
                "Start the Ollama app (or run 'ollama serve')."
            ) from exc
        names = []
        for item in response.models:
            name = getattr(item, "model", None) or getattr(item, "name", None)
            if name:
                names.append(str(name))
        return names

    def health(self) -> dict[str, Any]:
        """Is Ollama running and is the chat model installed?"""
        try:
            names = self.list_models()
        except LLMError as exc:
            return {"ok": False, "message": str(exc), "models": []}
        if not _model_available(self.model, names):
            return {
                "ok": False,
                "message": f"Ollama is running, but the model '{self.model}' is not installed. "
                f"Run:  ollama pull {self.model}",
                "models": names,
            }
        return {"ok": True, "message": f"Ollama is running and '{self.model}' is installed.", "models": names}


@lru_cache(maxsize=1)
def get_llm() -> OllamaLLM:
    """The shared language model client."""
    return OllamaLLM()
