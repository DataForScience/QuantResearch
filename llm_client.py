"""One LLM client for every notebook in the book.

Each chapter notebook talks to a model through one method, complete(prompt)
-> text. This module puts a hosted model behind that contract, so a notebook
moves between providers by changing one line:

    from llm_client import LLMClient

    llm = LLMClient()                      # Anthropic, claude-haiku-5-5
    llm = LLMClient("openai")              # OpenAI Responses API
    llm = LLMClient("selfhosted", "qwen3-32b", base_url="http://gpu-box:8000/v1")

    text = llm.complete(prompt, system="Answer with JSON only.")
    text = llm.complete(prompt, schema=Triage)  # provider-enforced JSON schema
    print(llm.last.input_tokens, llm.last.cost_usd, llm.usage.cost_usd)

Providers
---------
anthropic   The default. Uses the official anthropic SDK and claude-haiku-5-5.
            Thinking runs in the model's adaptive mode; pass effort="low"
            through "max" to trade depth for cost. Server-side refusal
            fallbacks are on by default, so a request the model declines on
            policy grounds is re-run on a fallback model inside the same
            call; pass fallbacks=False to turn that off. A refusal that
            survives raises LLMRefusal. Claude 5 and Opus 4.7+ models reject
            sampling parameters, so temperature is only forwarded to older
            models.
openai      Uses the official openai SDK through the Responses API. The
            default model comes from OPENAI_MODEL or falls back to gpt-5.
            A refusal raises LLMRefusal. No price table ships for OpenAI
            models; pass price_in and price_out in USD per million tokens
            for cost tracking.
selfhosted  A model served on another machine behind an OpenAI-compatible
            Chat Completions endpoint: vLLM, Ollama, llama.cpp's
            llama-server, LM Studio, or TGI. Uses the openai SDK pointed at
            base_url, such as http://gpu-box:8000/v1 (vLLM) or
            http://gpu-box:11434/v1 (Ollama). The model id is the name the
            server knows the model by and has no default. Most servers need
            no key; set LLM_API_KEY or pass api_key when one sits behind an
            auth proxy or was started with --api-key. Costs are zero unless
            price_in and price_out are passed.

Structured output
-----------------
Pass schema=Model, a Pydantic model class, to complete() and the provider
constrains the answer to the model's JSON schema: Anthropic through
output_config.format, OpenAI through a strict text.format, a self-hosted
server through response_format (guided decoding on vLLM, a grammar on
llama.cpp and Ollama; how faithfully depends on the server). The text then
parses as JSON with the schema's fields, types, and enum values, unless the
answer was cut off at max_tokens or the model refused. Constraints a
provider does not enforce, such as numeric bounds on Anthropic and custom
validators on both, and the meaning of the answer remain the caller's to
check, so validate the text with Model as before.

Configuration
-------------
The provider and model come from the constructor or, when omitted, from
LLM_PROVIDER and LLM_MODEL in the environment. Keys come from
ANTHROPIC_API_KEY and OPENAI_API_KEY; the anthropic SDK also picks up an `ant auth login` profile.
A self-hosted server's address comes from base_url or LLM_BASE_URL, and its
optional key from api_key or LLM_API_KEY. An explicit base_url also works for
the hosted providers, to route them through a proxy or gateway.
A .env file in the working directory, its parent, or next to this module
is read on construction for any of those names that are not already set.

Accounting
----------
Every call records an LLMResponse in `last` with the text, token counts,
cost, latency, stop reason, and the raw SDK object, and adds to the
cumulative `usage`. Token counts come from the provider's usage report.
Prices for Anthropic models are in PRICES, USD
per million tokens; cache reads and writes are priced at the published
multipliers.

Caching
-------
Pass cache="data/llm_cache.jsonl" to store every hosted answer on disk,
keyed by provider, model, system prompt, prompt, max_tokens, temperature,
effort, stop sequences, and schema. The server address is not part of the
key, so a cache recorded against one self-hosted machine replays on another
serving the same model id. A repeated request replays the stored answer
with its original tokens and latency, priced at the client's current rates,
flags it `cached`, and counts it in `usage.cached`, so a rerun costs nothing
and, while prices are unchanged, prints the same numbers. A replay returns at
once; set replay_latency=True to have it wait as long as the original call
took, so a wall-clock measurement such as a concurrency speedup survives a
rerun.
Each answer is appended as it arrives, so an interrupted batch resumes
where it stopped. Refusals are stored and raised again; errors are not
stored. A repeated prompt returns the same answer, so the cache is for
replay, not for sampling. Delete the file to fetch fresh answers.

A request served from the cache never builds an SDK client, so a reader with
no key replays a shipped cache file in full. Only a request the cache has not
seen, such as an edited prompt, needs a key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

__all__ = [
    "LLMClient", "LLMResponse", "Usage", "LLMError", "LLMAuthError", "LLMRefusal",
    "ResponseCache", "PRICES", "strip_fences",
]

PROVIDERS = ("anthropic", "openai", "selfhosted")
DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-5",
    "selfhosted": None,  # whatever the server is running; must be named
}
NO_KEY = "EMPTY"  # the openai SDK insists on a key; keyless servers ignore it
DEFAULT_MAX_TOKENS = 4096
STREAM_THRESHOLD = 16000  # non-streaming requests above this risk HTTP timeouts
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# USD per million tokens: (input, output). Cache reads bill at 0.1x input,
# cache writes at 1.25x input.
PRICES = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5": (10.00, 50.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),  # cache hits bill at 0.05x input, half the 0.1x CACHE_READ_MULTIPLIER
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens; longer prompts bill at 5x
    "claude-haiku-4-5": (1.00, 5.00),
}
CACHE_READ_MULTIPLIER = 0.10
CACHE_WRITE_MULTIPLIER = 1.25

# Claude models that reject temperature, top_p, and top_k with a 400.
NO_SAMPLING_RE = re.compile(r"claude-(fable|mythos|opus-5|opus-4-[78]|sonnet-5)")
FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?|\n?\s*```\s*$")
ENV_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER", "LLM_MODEL", "OPENAI_MODEL",
            "LLM_BASE_URL", "LLM_API_KEY")
CACHED_FIELDS = ("text", "model", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
                 "latency_s", "stop_reason", "truncated")


class LLMError(RuntimeError):
    """Base class for errors this module raises."""


class LLMAuthError(LLMError):
    """The provider rejected the credentials, or none were found."""


class LLMRefusal(LLMError):
    """The model declined the request on policy grounds."""

    def __init__(self, message: str, category: Optional[str] = None, explanation: Optional[str] = None):
        super().__init__(message)
        self.category = category
        self.explanation = explanation


@dataclass
class Usage:
    """Cumulative accounting across calls."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cached: int = 0

    def add(self, response: "LLMResponse") -> None:
        self.calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.cache_read_tokens += response.cache_read_tokens
        self.cache_write_tokens += response.cache_write_tokens
        self.cost_usd += response.cost_usd
        self.latency_s += response.latency_s
        self.cached += int(response.cached)

    def summary(self) -> str:
        per_call = self.cost_usd / self.calls if self.calls else 0.0
        replayed = f" ({self.cached} replayed from cache)" if self.cached else ""
        return (
            f"{self.calls} calls{replayed}, {self.input_tokens} in / {self.output_tokens} out tokens, "
            f"${self.cost_usd:.4f} total (${per_call:.5f} per call), {self.latency_s:.1f}s"
        )


@dataclass
class LLMResponse:
    """One completion with its accounting."""

    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    stop_reason: Optional[str] = None
    truncated: bool = False
    cached: bool = False
    raw: Any = field(default=None, repr=False)


def strip_fences(text: str) -> str:
    """Remove a markdown code fence around a response, the classic JSON-mode slip."""
    return FENCE_RE.sub("", text.strip()).strip()


def load_env_file(names: Iterable[str] = ENV_KEYS) -> None:
    """Read .env from the working directory, its parent, or next to this
    module, setting only the listed names that are not already set."""
    wanted = set(names)
    candidates = [Path.cwd() / ".env", Path.cwd().parent / ".env", Path(__file__).resolve().parent / ".env"]
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            if key in wanted and key not in os.environ:
                os.environ[key] = value.strip().strip("\"'")


def price_for(model: str, price_in: Optional[float], price_out: Optional[float]) -> tuple:
    if price_in is not None and price_out is not None:
        return price_in, price_out
    if model in PRICES:
        return PRICES[model]
    # A dated or regional alias of a known model shares its price.
    for known, prices in PRICES.items():
        if model.startswith(known):
            return prices
    return None


class ResponseCache:
    """Append-only JSON-lines store of hosted answers, one record per request key."""

    def __init__(self, path):
        self.path = Path(path)
        self.entries: dict = {}
        self._needs_newline = False
        self._lock = threading.Lock()  # complete() may run in many worker threads at once
        if self.path.is_file():
            content = self.path.read_text(encoding="utf-8")
            # an interrupted write leaves a partial last line: skip it, start the next record on a fresh line
            self._needs_newline = bool(content) and not content.endswith("\n")
            for line in content.splitlines():
                try:
                    record = json.loads(line)
                    self.entries[record["key"]] = record
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return f"ResponseCache({str(self.path)!r}, entries={len(self)})"

    def get(self, key: str) -> Optional[dict]:
        return self.entries.get(key)

    def put(self, record: dict) -> None:
        with self._lock:
            self.entries[record["key"]] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(("\n" if self._needs_newline else "") + json.dumps(record) + "\n")
            self._needs_newline = False


class LLMClient:
    """A provider-neutral client with the complete(prompt) -> text contract.

    Parameters
    ----------
    provider : "anthropic" (default), "openai", or "selfhosted". Falls back
        to LLM_PROVIDER in the environment when omitted.
    model : model id. Defaults per provider, or LLM_MODEL from the environment.
        Required for "selfhosted".
    api_key : explicit key; otherwise the SDK reads its own environment, or
        LLM_API_KEY for "selfhosted".
    base_url : the server's OpenAI-compatible endpoint, such as
        "http://gpu-box:8000/v1". Required for "selfhosted", where it falls
        back to LLM_BASE_URL; optional for the hosted providers.
    system : default system prompt for every call; complete() can override.
    max_tokens : output cap per call, 4096 by default. Calls at or above
        16000 stream to avoid HTTP timeouts.
    temperature : forwarded to OpenAI and to older Claude models only.
    effort : Anthropic only. "low", "medium", "high", "xhigh", or "max".
    fallbacks : Anthropic only. Server-side refusal fallbacks, on by default.
    timeout, max_retries : passed to the SDK client.
    price_in, price_out : USD per million tokens, overriding the price table.
    cache : path of a JSON-lines file that stores every answer and replays
        it when the same request comes again.
    replay_latency : when True, a replayed answer waits for its recorded
        latency before returning. Can be toggled on the instance.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        system: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: Optional[float] = None,
        effort: Optional[str] = None,
        fallbacks: bool = True,
        timeout: float = 600.0,
        max_retries: int = 3,
        price_in: Optional[float] = None,
        price_out: Optional[float] = None,
        cache: Optional[str | os.PathLike] = None,
        replay_latency: bool = False,
        load_env: bool = True,
    ):
        if load_env:
            load_env_file()
        provider = (provider or os.environ.get("LLM_PROVIDER") or "anthropic").lower()
        if provider not in PROVIDERS:
            raise LLMError(f"Unknown provider {provider!r}. Choose one of {', '.join(PROVIDERS)}.")
        self.provider = provider
        if model is None:
            model = os.environ.get("LLM_MODEL") or (
                os.environ.get("OPENAI_MODEL") if provider == "openai" else None
            ) or DEFAULT_MODELS[provider]
        if model is None:
            raise LLMError("A self-hosted server needs a model id: pass model or set LLM_MODEL.")
        self.model = model
        if base_url is None and provider == "selfhosted":
            base_url = os.environ.get("LLM_BASE_URL")
        self.base_url = base_url
        self.system = system
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.effort = effort
        self.fallbacks = fallbacks and provider == "anthropic"
        self.timeout = timeout
        self.max_retries = max_retries
        self.prices = price_for(model, price_in, price_out)
        self.cache = ResponseCache(cache) if cache is not None else None
        self.replay_latency = replay_latency
        self._client = None
        self.usage = Usage()
        self.last: Optional[LLMResponse] = None
        self._api_key = api_key

    def __repr__(self) -> str:
        where = f", base_url={self.base_url!r}" if self.base_url else ""
        return f"LLMClient(provider={self.provider!r}, model={self.model!r}{where}, calls={self.usage.calls})"

    # --- public API -----------------------------------------------------------

    def complete(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[Sequence[str]] = None,
        schema: Optional[type] = None,
    ) -> str:
        """Return the model's text for one prompt. Accounting lands in
        `last` and `usage`. Raises LLMRefusal when the model declines,
        and LLMAuthError when the provider rejects the credentials. With a
        cache, a request seen before is replayed instead of sent. A schema,
        a Pydantic model class, has the provider constrain the text to its
        JSON schema; the text still needs validating with that class."""
        if schema is not None and not (isinstance(schema, type) and hasattr(schema, "model_json_schema")):
            raise LLMError(f"schema must be a Pydantic model class, not {schema!r}.")
        system = self.system if system is None else system
        max_tokens = self.max_tokens if max_tokens is None else max_tokens
        temperature = self.temperature if temperature is None else temperature
        key = self._cache_key(prompt, system, max_tokens, temperature, stop, schema) if self.cache is not None else None
        record = self.cache.get(key) if key else None
        if record is not None:
            response = self._replay(record)
            if self.replay_latency:
                time.sleep(response.latency_s)
        else:
            started = time.perf_counter()
            try:
                if self.provider == "anthropic":
                    response = self._complete_anthropic(prompt, system, max_tokens, temperature, stop, schema)
                elif self.provider == "selfhosted":
                    response = self._complete_selfhosted(prompt, system, max_tokens, temperature, stop, schema)
                else:
                    response = self._complete_openai(prompt, system, max_tokens, temperature, schema)
            except LLMRefusal as err:
                if key:
                    self.cache.put({"key": key, "provider": self.provider, "model": self.model, "refusal": {
                        "message": str(err), "category": err.category, "explanation": err.explanation}})
                raise
            response.latency_s = time.perf_counter() - started
            if key:
                self.cache.put({"key": key, "provider": response.provider,
                                **{name: getattr(response, name) for name in CACHED_FIELDS}})
        response.cost_usd = self._cost(response)
        self.last = response
        self.usage.add(response)
        return response.text

    def reset_usage(self) -> None:
        self.usage = Usage()
        self.last = None

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """Price a hypothetical call at this client's rates, USD."""
        if self.prices is None:
            return 0.0
        price_in, price_out = self.prices
        return input_tokens * price_in / 1e6 + output_tokens * price_out / 1e6

    # --- cache ----------------------------------------------------------------

    def _cache_key(self, prompt, system, max_tokens, temperature, stop, schema) -> str:
        request = {"provider": self.provider, "model": self.model, "system": system, "prompt": prompt,
                   "max_tokens": max_tokens, "temperature": temperature, "effort": self.effort,
                   "stop": list(stop) if stop else None}
        if schema is not None:  # omitted when unset, so keys in existing cache files keep matching
            request["schema"] = schema.model_json_schema()
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()

    def _replay(self, record: dict) -> LLMResponse:
        refusal = record.get("refusal")
        if refusal:
            raise LLMRefusal(refusal["message"], category=refusal.get("category"),
                             explanation=refusal.get("explanation"))
        fields = {name: record[name] for name in CACHED_FIELDS if name in record}
        return LLMResponse(provider=record.get("provider", self.provider), cached=True, **fields)

    # --- accounting -----------------------------------------------------------

    def _cost(self, response: LLMResponse) -> float:
        if self.prices is None:
            return 0.0
        price_in, price_out = self.prices
        return (
            response.input_tokens * price_in
            + response.cache_read_tokens * price_in * CACHE_READ_MULTIPLIER
            + response.cache_write_tokens * price_in * CACHE_WRITE_MULTIPLIER
            + response.output_tokens * price_out
        ) / 1e6

    # --- anthropic ------------------------------------------------------------

    def _anthropic(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as err:
                raise LLMError("The anthropic package is not installed. Run: uv add anthropic") from err
            kwargs = {"timeout": self.timeout, "max_retries": self.max_retries}
            if self._api_key:
                kwargs["api_key"] = self._api_key
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _complete_anthropic(self, prompt, system, max_tokens, temperature, stop, schema) -> LLMResponse:
        client = self._anthropic()  # first, so a missing package raises its LLMError, not ImportError
        import anthropic

        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        output_config: dict = {}
        if self.effort:
            output_config["effort"] = self.effort
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": anthropic.transform_schema(schema)}
        if output_config:
            kwargs["output_config"] = output_config
        if temperature is not None and not NO_SAMPLING_RE.search(self.model):
            kwargs["temperature"] = temperature
        if stop:
            kwargs["stop_sequences"] = list(stop)

        def call(with_fallbacks: bool):
            api = client.beta.messages if with_fallbacks else client.messages
            request = dict(kwargs)
            if with_fallbacks:
                request["betas"] = [FALLBACK_BETA]
                request["fallbacks"] = "default"
            if max_tokens >= STREAM_THRESHOLD:
                with api.stream(**request) as stream:
                    return stream.get_final_message()
            return api.create(**request)

        try:
            try:
                message = call(self.fallbacks)
            except anthropic.BadRequestError as err:
                # A platform that lacks the fallback beta rejects the request;
                # drop the feature for this client and retry once.
                if self.fallbacks and "fallback" in str(err).lower():
                    self.fallbacks = False
                    message = call(False)
                else:
                    raise
        except anthropic.AuthenticationError as err:
            raise LLMAuthError(
                "Anthropic rejected the credentials, or none were found, for a request the cache "
                "has not seen. Set ANTHROPIC_API_KEY or run `ant auth login`."
            ) from err
        except anthropic.PermissionDeniedError as err:
            raise LLMAuthError(f"Anthropic denied access to {self.model}: {err.message}") from err
        except anthropic.NotFoundError as err:
            raise LLMError(f"Anthropic has no model {self.model!r}: {err.message}") from err
        except anthropic.RateLimitError as err:
            raise LLMError(f"Anthropic rate limit hit after {self.max_retries} retries: {err.message}") from err
        except anthropic.APIStatusError as err:
            raise LLMError(f"Anthropic API error {err.status_code}: {err.message}") from err
        except anthropic.APIConnectionError as err:
            raise LLMError(f"Could not reach the Anthropic API: {err}") from err

        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None)
            explanation = getattr(details, "explanation", None)
            raise LLMRefusal(
                f"{message.model} declined the request" + (f" ({category})" if category else "") + ".",
                category=category, explanation=explanation,
            )
        text = "".join(block.text for block in message.content if block.type == "text")
        usage = message.usage
        return LLMResponse(
            text=text, provider="anthropic", model=message.model,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            stop_reason=message.stop_reason, truncated=message.stop_reason == "max_tokens", raw=message,
        )

    # --- openai ---------------------------------------------------------------

    def _openai(self):
        if self._client is None:
            try:
                import openai
            except ImportError as err:
                raise LLMError("The openai package is not installed. Run: uv add openai") from err
            kwargs = {"timeout": self.timeout, "max_retries": self.max_retries}
            if self._api_key:
                kwargs["api_key"] = self._api_key
            if self.base_url:
                kwargs["base_url"] = self.base_url
            try:
                self._client = openai.OpenAI(**kwargs)
            except openai.OpenAIError as err:
                raise LLMAuthError(
                    "OpenAI needs a key for a request the cache has not seen. Set OPENAI_API_KEY or pass api_key."
                ) from err
        return self._client

    def _complete_openai(self, prompt, system, max_tokens, temperature, schema) -> LLMResponse:
        client = self._openai()  # first, so a missing package raises its LLMError, not ImportError
        import openai

        kwargs: dict = {"model": self.model, "input": prompt, "max_output_tokens": max_tokens}
        if system:
            kwargs["instructions"] = system
        if temperature is not None:
            kwargs["temperature"] = temperature
        if schema is not None:
            from openai.lib._pydantic import to_strict_json_schema

            kwargs["text"] = {"format": {"type": "json_schema", "name": schema.__name__,
                                         "schema": to_strict_json_schema(schema), "strict": True}}
        try:
            response = client.responses.create(**kwargs)
        except openai.AuthenticationError as err:
            raise LLMAuthError(
                "OpenAI rejected the credentials. Set OPENAI_API_KEY or pass api_key."
            ) from err
        except openai.NotFoundError as err:
            raise LLMError(f"OpenAI has no model {self.model!r}: {err}") from err
        except openai.RateLimitError as err:
            raise LLMError(f"OpenAI rate limit hit after {self.max_retries} retries: {err}") from err
        except openai.APIStatusError as err:
            raise LLMError(f"OpenAI API error {err.status_code}: {err}") from err
        except openai.APIConnectionError as err:
            raise LLMError(f"Could not reach the OpenAI API: {err}") from err
        refusal = next((part.refusal for item in response.output if item.type == "message"
                        for part in item.content if part.type == "refusal"), None)
        if refusal:
            raise LLMRefusal(f"{getattr(response, 'model', self.model)} declined the request.", explanation=refusal)
        usage = getattr(response, "usage", None)
        status = getattr(response, "status", None)
        incomplete = getattr(response, "incomplete_details", None)
        reason = getattr(incomplete, "reason", None) if incomplete else None
        return LLMResponse(
            text=response.output_text, provider="openai", model=getattr(response, "model", self.model),
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            stop_reason=reason or status, truncated=reason == "max_output_tokens", raw=response,
        )

    # --- self-hosted ----------------------------------------------------------

    def _selfhosted(self):
        if self._client is None:
            if not self.base_url:
                raise LLMError(
                    "A self-hosted server needs an address for a request the cache has not seen. "
                    "Pass base_url, such as 'http://gpu-box:8000/v1', or set LLM_BASE_URL."
                )
            try:
                import openai
            except ImportError as err:
                raise LLMError("The openai package is not installed. Run: uv add openai") from err
            api_key = self._api_key or os.environ.get("LLM_API_KEY") or NO_KEY
            self._client = openai.OpenAI(base_url=self.base_url, api_key=api_key,
                                         timeout=self.timeout, max_retries=self.max_retries)
        return self._client

    def _complete_selfhosted(self, prompt, system, max_tokens, temperature, stop, schema) -> LLMResponse:
        # Chat Completions, not Responses: it is the API every OpenAI-compatible server implements.
        client = self._selfhosted()  # first, so a missing package raises its LLMError, not ImportError
        import openai

        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        kwargs: dict = {"model": self.model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if stop:
            kwargs["stop"] = list(stop)
        if schema is not None:
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "schema": schema.model_json_schema(), "strict": True}}
        try:
            response = client.chat.completions.create(**kwargs)
        except openai.AuthenticationError as err:
            raise LLMAuthError(
                f"The server at {self.base_url} rejected the key. Set LLM_API_KEY or pass api_key."
            ) from err
        except openai.NotFoundError as err:
            raise LLMError(f"The server at {self.base_url} has no model {self.model!r}: {err}") from err
        except openai.APIStatusError as err:
            raise LLMError(f"Server at {self.base_url} returned error {err.status_code}: {err}") from err
        except openai.APIConnectionError as err:
            raise LLMError(
                f"Could not reach {self.base_url}. Check the server is running and listening on "
                f"a network interface (not only 127.0.0.1), and that the port is open: {err}"
            ) from err
        if not response.choices:
            raise LLMError(f"The server at {self.base_url} returned no choices.")
        choice = response.choices[0]
        refusal = getattr(choice.message, "refusal", None)
        if refusal:
            raise LLMRefusal(f"{response.model or self.model} declined the request.", explanation=refusal)
        usage = response.usage
        return LLMResponse(
            text=choice.message.content or "", provider="selfhosted", model=response.model or self.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            stop_reason=choice.finish_reason, truncated=choice.finish_reason == "length", raw=response,
        )
