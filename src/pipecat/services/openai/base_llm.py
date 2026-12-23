#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base LLM service implementation for services that use the AsyncOpenAI client."""

import asyncio
import json
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from loguru import logger
from openai import (
    NOT_GIVEN,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AsyncStream,
    DefaultAsyncHttpxClient,
)
from openai._types import NotGiven as OpenAINotGiven
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel, Field

from pipecat.adapters.services.open_ai_adapter import OpenAILLMAdapter, OpenAILLMInvocationParams
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallsFromLLMInfoFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.services.settings import NOT_GIVEN as _NOT_GIVEN
from pipecat.services.settings import LLMSettings, _NotGiven, assert_given
from pipecat.utils.deprecation import deprecated
from pipecat.utils.text.alnum_utils import has_alnum
from pipecat.utils.tracing.service_decorators import traced_llm

# First-chunk hedging: the wait before a second request when the first one failed
# early, and the longest server-requested wait worth honoring within a turn.
_HEDGE_RETRY_DELAY_SECS = 0.5
_HEDGE_MAX_RETRY_AFTER_SECS = 2.0


def _retry_after_secs(headers: httpx.Headers) -> float | None:
    """The wait a rate-limited response asks for, or None if it names none."""
    try:
        if "retry-after-ms" in headers:
            return float(headers["retry-after-ms"]) / 1000
        value = headers.get("retry-after")
        if value is None:
            return None
        try:
            return float(value)
        except ValueError:
            return (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
    except (ValueError, TypeError):
        return None


def _hedge_after_failure(error: BaseException) -> tuple[str, float] | None:
    """(reason, wait) for a second request after ``error``, or None to give up."""
    if isinstance(error, (APIConnectionError, httpx.TransportError)):
        return "connection", _HEDGE_RETRY_DELAY_SECS
    if isinstance(error, APIStatusError) and error.status_code >= 500:
        return "http_5xx", _HEDGE_RETRY_DELAY_SECS
    if isinstance(error, APIStatusError) and error.status_code == 429:
        wait = _retry_after_secs(error.response.headers)
        if wait is None:
            return "http_429", _HEDGE_RETRY_DELAY_SECS
        if wait <= _HEDGE_MAX_RETRY_AFTER_SECS:
            return "http_429", max(0.0, wait)
    return None


class _StartedStream:
    """A chat completion stream whose first chunk was already read.

    Iterating yields that chunk, then the rest from the same iterator.
    """

    def __init__(self, stream: AsyncStream[ChatCompletionChunk]):
        self._stream = stream
        self._iterator = stream.__aiter__()
        self._first: ChatCompletionChunk | None = None
        self.empty = False

    @classmethod
    async def open(cls, client: AsyncOpenAI, params: dict) -> "_StartedStream":
        """Send the request and read up to the first chunk; closes itself on failure."""
        started = cls(await client.chat.completions.create(**params))
        try:
            started._first = await started._iterator.__anext__()
        except StopAsyncIteration:
            started.empty = True
        except BaseException:
            await started.aclose()
            await started.close()
            raise
        return started

    def __aiter__(self):
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if self._first is not None:
            chunk, self._first = self._first, None
            return chunk
        return await self._iterator.__anext__()

    async def aclose(self):
        await self._iterator.aclose()

    async def close(self):
        await self._stream.close()


@dataclass
class OpenAILLMSettings(LLMSettings):
    """Settings for BaseOpenAILLMService.

    Parameters:
        max_completion_tokens: Maximum completion tokens to generate.
    """

    # Override inherited LLMSettings fields to also accept openai's NotGiven
    # sentinel. The service stores openai's NOT_GIVEN in these fields so they
    # can be passed through unchanged to the AsyncOpenAI client.
    frequency_penalty: float | None | _NotGiven | OpenAINotGiven = field(
        default_factory=lambda: _NOT_GIVEN
    )
    presence_penalty: float | None | _NotGiven | OpenAINotGiven = field(
        default_factory=lambda: _NOT_GIVEN
    )
    seed: int | None | _NotGiven | OpenAINotGiven = field(default_factory=lambda: _NOT_GIVEN)
    temperature: float | None | _NotGiven | OpenAINotGiven = field(
        default_factory=lambda: _NOT_GIVEN
    )
    top_p: float | None | _NotGiven | OpenAINotGiven = field(default_factory=lambda: _NOT_GIVEN)
    max_tokens: int | None | _NotGiven | OpenAINotGiven = field(default_factory=lambda: _NOT_GIVEN)
    max_completion_tokens: int | None | _NotGiven | OpenAINotGiven = field(
        default_factory=lambda: _NOT_GIVEN
    )


class BaseOpenAILLMService(LLMService[OpenAILLMAdapter]):
    """Base class for all services that use the AsyncOpenAI client.

    This service consumes LLMContextFrame frames, which contain a reference to
    an LLMContext object. The context defines what is sent to the LLM for
    completion, including user, assistant, and system messages, as well as tool
    choices and function call configurations.
    """

    Settings = OpenAILLMSettings
    _settings: Settings

    supports_developer_role: bool = True
    """Whether this service's API supports the "developer" message role.

    OpenAI's native API supports it, but some OpenAI-compatible services
    (e.g. Cerebras) do not. Subclasses that don't support it should set
    this to ``False``, which causes the adapter to convert "developer"
    messages to "user" messages before sending them to the API.
    """

    @deprecated(
        "`BaseOpenAILLMService.InputParams` is deprecated since 0.0.105 and will be removed in "
        "2.0.0. Use `BaseOpenAILLMService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Input parameters for OpenAI model configuration.

        .. deprecated:: 0.0.105
            Use ``settings=BaseOpenAILLMService.Settings(...)`` instead of
            ``params=InputParams(...)``.
            Will be removed in 2.0.0.

        Parameters:
            frequency_penalty: Penalty for frequent tokens (-2.0 to 2.0).
            presence_penalty: Penalty for new tokens (-2.0 to 2.0).
            seed: Random seed for deterministic outputs.
            temperature: Sampling temperature (0.0 to 2.0).
            top_k: Top-k sampling parameter (currently ignored by OpenAI).
            top_p: Top-p (nucleus) sampling parameter (0.0 to 1.0).
            max_tokens: Maximum tokens in response (deprecated, use max_completion_tokens).
            max_completion_tokens: Maximum completion tokens to generate.
            service_tier: Service tier to use (e.g., "auto", "flex", "priority").
            extra: Additional model-specific parameters.
        """

        frequency_penalty: float | None = Field(default_factory=lambda: NOT_GIVEN, ge=-2.0, le=2.0)
        presence_penalty: float | None = Field(default_factory=lambda: NOT_GIVEN, ge=-2.0, le=2.0)
        seed: int | None = Field(default_factory=lambda: NOT_GIVEN, ge=0)
        temperature: float | None = Field(default_factory=lambda: NOT_GIVEN, ge=0.0, le=2.0)
        # Note: top_k is currently not supported by the OpenAI client library,
        # so top_k is ignored right now.
        top_k: int | None = Field(default=None, ge=0)
        top_p: float | None = Field(default_factory=lambda: NOT_GIVEN, ge=0.0, le=1.0)
        max_tokens: int | None = Field(default_factory=lambda: NOT_GIVEN, ge=1)
        max_completion_tokens: int | None = Field(default_factory=lambda: NOT_GIVEN, ge=1)
        service_tier: str | None = Field(default_factory=lambda: NOT_GIVEN)
        extra: dict[str, Any] | None = Field(default_factory=dict)

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key=None,
        base_url=None,
        organization=None,
        project=None,
        default_headers: Mapping[str, str] | None = None,
        service_tier: str | None = None,
        params: InputParams | None = None,
        settings: Settings | None = None,
        retry_timeout_secs: float | None = 5.0,
        retry_on_timeout: bool | None = False,
        first_chunk_timeout_secs: float | None = None,
        first_chunk_hedge_after_secs: float | None = None,
        stream_idle_timeout_secs: float | None = None,
        fallback_user_message: str | None = None,
        **kwargs,
    ):
        """Initialize the BaseOpenAILLMService.

        Args:
            model: The OpenAI model name to use (e.g., "gpt-4.1", "gpt-4o").

                .. deprecated:: 0.0.105
                    Use ``settings=BaseOpenAILLMService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            api_key: OpenAI API key. If None, uses environment variable.
            base_url: Custom base URL for OpenAI API. If None, uses default.
            organization: OpenAI organization ID.
            project: OpenAI project ID.
            default_headers: Additional HTTP headers to include in requests.
            service_tier: Service tier to use (e.g., "auto", "flex", "priority").
            params: Input parameters for model configuration and behavior.

                .. deprecated:: 0.0.105
                    Use ``settings=BaseOpenAILLMService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            retry_timeout_secs: Request timeout in seconds. Defaults to 5.0 seconds.
            retry_on_timeout: Whether to retry the request once if it times out.
            first_chunk_timeout_secs: How long to wait for the first streamed chunk
                before ending the completion with an ``LLM completion timeout``
                error. ``None`` (the default) waits as long as the HTTP client does.
            first_chunk_hedge_after_secs: When a streamed completion has produced
                nothing for this long, send the same request once more and use
                whichever answers first. A first request that fails early with a
                connection error, a 5xx or a short rate limit is also followed by
                one more. At most two requests are sent per completion (the SDK's
                own retries are off for these), all within
                ``first_chunk_timeout_secs``, which must be longer.
                ``run_inference`` is unaffected; ``retry_on_timeout`` and any
                override of ``get_chat_completions`` are bypassed. ``None`` (the
                default) disables it.
            stream_idle_timeout_secs: How long to wait for each later chunk. A
                stream that stops producing without closing otherwise stays open
                until the HTTP client's read timeout. ``None`` disables the bound.
            fallback_user_message: Appended as a ``user`` message to a request
                whose messages contain no ``user`` or ``tool`` entry (e.g. an
                opening turn that carries only the system prompt), for endpoints
                that reject such requests. Only the outgoing request changes; the
                context is left untouched. ``None`` (the default) sends the
                messages as-is.
            **kwargs: Additional arguments passed to the parent LLMService.
        """
        if first_chunk_hedge_after_secs is not None and (
            first_chunk_timeout_secs is None
            or first_chunk_timeout_secs <= first_chunk_hedge_after_secs
        ):
            raise ValueError("first_chunk_hedge_after_secs needs a longer first_chunk_timeout_secs")

        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="gpt-4.1",
            system_instruction=None,
            frequency_penalty=NOT_GIVEN,
            presence_penalty=NOT_GIVEN,
            seed=NOT_GIVEN,
            temperature=NOT_GIVEN,
            top_p=NOT_GIVEN,
            top_k=None,
            max_tokens=NOT_GIVEN,
            max_completion_tokens=NOT_GIVEN,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            extra={},
        )

        # 2. Apply direct init arg overrides (no warnings in base class)
        if model is not None:
            default_settings.model = model

        # 3. Apply params overrides — only if settings not provided
        if params is not None and not settings:
            default_settings.frequency_penalty = params.frequency_penalty
            default_settings.presence_penalty = params.presence_penalty
            default_settings.seed = params.seed
            default_settings.temperature = params.temperature
            default_settings.top_p = params.top_p
            default_settings.max_tokens = params.max_tokens
            default_settings.max_completion_tokens = params.max_completion_tokens
            if isinstance(params.extra, dict):
                default_settings.extra = params.extra

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            settings=default_settings,
            **kwargs,
        )
        self._service_tier = service_tier
        self._retry_timeout_secs = retry_timeout_secs
        self._retry_on_timeout = retry_on_timeout
        self._first_chunk_timeout_secs = first_chunk_timeout_secs
        self._first_chunk_hedge_after_secs = first_chunk_hedge_after_secs
        self._hedge_cleanup_tasks: set[asyncio.Task] = set()
        self._stream_idle_timeout_secs = stream_idle_timeout_secs
        self._fallback_user_message = fallback_user_message
        self._full_model_name: str = ""
        self._client = self.create_client(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            default_headers=default_headers,
            **kwargs,
        )

        if self._settings.system_instruction:
            logger.debug(f"{self}: Using system instruction: {self._settings.system_instruction}")

        # Store pending function calls that need to be executed after TTS
        self._pending_function_calls = []

    def create_client(
        self,
        api_key=None,
        base_url=None,
        organization=None,
        project=None,
        default_headers=None,
        **kwargs,
    ):
        """Create an AsyncOpenAI client instance.

        Args:
            api_key: OpenAI API key.
            base_url: Custom base URL for the API.
            organization: OpenAI organization ID.
            project: OpenAI project ID.
            default_headers: Additional HTTP headers.
            **kwargs: Additional client configuration arguments.

        Returns:
            Configured AsyncOpenAI client instance.
        """
        return AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            http_client=DefaultAsyncHttpxClient(
                limits=httpx.Limits(
                    max_keepalive_connections=100, max_connections=1000, keepalive_expiry=None
                )
            ),
            default_headers=default_headers,
        )

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as OpenAI service supports metrics generation.
        """
        return True

    def set_full_model_name(self, full_model_name: str):
        """Set the full AI model name.

        Args:
            full_model_name: The full name of the AI model to use.
        """
        self._full_model_name = full_model_name

    def get_full_model_name(self):
        """Get the current full model name.

        Returns:
            The full name of the AI model being used.
        """
        return self._full_model_name

    async def get_chat_completions(self, context: LLMContext) -> AsyncStream[ChatCompletionChunk]:
        """Get streaming chat completions from OpenAI API with optional timeout and retry.

        Args:
            context: Context to use for the chat completion.
                Contains messages, tools, and tool choice.

        Returns:
            Async stream of chat completion chunks.
        """
        params = self._chat_completion_params(context)

        if self._retry_on_timeout:
            try:
                chunks = await asyncio.wait_for(
                    self._client.chat.completions.create(**params), timeout=self._retry_timeout_secs
                )
                return chunks
            except (TimeoutError, APITimeoutError):
                # Retry, this time without a timeout so we get a response
                logger.debug(f"{self}: Retrying chat completion due to timeout")
                chunks = await self._client.chat.completions.create(**params)
                return chunks
        else:
            chunks = await self._client.chat.completions.create(**params)
            return chunks

    def _chat_completion_params(self, context: LLMContext) -> dict:
        """The streaming request for ``context``."""
        adapter = self.get_llm_adapter()
        logger.debug(
            f"{self}: Generating chat from context {adapter.get_messages_for_logging(context)}"
        )

        params_from_context = adapter.get_llm_invocation_params(
            context,
            system_instruction=assert_given(self._settings.system_instruction),
            convert_developer_to_user=not self.supports_developer_role,
        )

        return self.build_chat_completion_params(params_from_context)

    async def _first_responder(
        self, context: LLMContext, hedge_after: float, total: float
    ) -> _StartedStream:
        """Open the completion, hedged with a second identical request if needed.

        Returns the first stream to produce a chunk. Whatever else was started is
        cancelled and closed in the background, so it never delays the winner.

        Raises:
            TimeoutError: ``total`` seconds passed without a chunk.
            Exception: The last failure, when no request is left to wait for.
        """
        loop = asyncio.get_running_loop()
        params = self._chat_completion_params(context)
        client = self._client.with_options(max_retries=0)
        started_at = loop.time()
        deadline = started_at + total
        first = asyncio.create_task(_StartedStream.open(client, params))
        attempts, winner = [first], None
        reason, waited, outcome, errors = "slow", 0.0, "cancelled", []
        empty = None
        try:
            await asyncio.wait({first}, timeout=hedge_after)
            if first.done():
                error = first.exception()
                if error is None:
                    winner = first
                    return first.result()
                retry = _hedge_after_failure(error)
                if retry is None or loop.time() + retry[1] >= deadline:
                    raise error
                reason, delay = retry
                errors.append(error)
                await asyncio.sleep(delay)

            waited = loop.time() - started_at
            pending = {t for t in attempts if not t.done()}
            attempts.append(asyncio.create_task(_StartedStream.open(client, params)))
            pending.add(attempts[1])
            while pending:
                done, pending = await asyncio.wait(
                    pending,
                    timeout=max(0.0, deadline - loop.time()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    outcome = "failed"
                    errors.append(TimeoutError())
                    raise errors[-1]
                for task in (t for t in attempts if t in done):
                    if task.exception() is not None:
                        errors.append(task.exception())
                    elif task.result().empty:
                        empty = task
                    else:
                        winner = task
                        outcome = "first_won" if task is first else "hedge_won"
                        return task.result()
            outcome = "failed"
            if errors:
                raise errors[-1]
            winner = empty
            return empty.result()
        finally:
            for task in attempts:
                if task is not winner:
                    self._discard_attempt(task)
            if len(attempts) > 1:
                kinds = [type(e).__name__ for e in errors] + (["empty"] if empty else [])
                failures = ",".join(kinds) or "none"
                logger.info(
                    f"{self}: first-chunk hedge reason={reason} waited={waited:.2f}s "
                    f"outcome={outcome} errors={failures}"
                )

    def _discard_attempt(self, attempt: asyncio.Task):
        """Cancel a losing request and close its stream, without waiting for it."""

        async def close():
            attempt.cancel()
            [result] = await asyncio.gather(attempt, return_exceptions=True)
            if isinstance(result, _StartedStream):
                await result.aclose()
                await result.close()

        task = asyncio.create_task(close())
        self._hedge_cleanup_tasks.add(task)
        task.add_done_callback(self._hedge_cleanup_tasks.discard)

    async def _finish_hedge_cleanup(self):
        await asyncio.gather(*self._hedge_cleanup_tasks, return_exceptions=True)

    async def cleanup(self):
        """Clean up resources, including requests that lost a first-chunk hedge."""
        await super().cleanup()
        await self._finish_hedge_cleanup()

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Build parameters for chat completion request.

        Subclasses can override this to customize parameters for different providers.

        Args:
            params_from_context: Parameters, derived from the LLM context, to
                use for the chat completion. Contains messages, tools, and tool
                choice.

        Returns:
            Dictionary of parameters for the chat completion request.
        """
        params = {
            "model": self._settings.model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "frequency_penalty": self._settings.frequency_penalty,
            "presence_penalty": self._settings.presence_penalty,
            "seed": self._settings.seed,
            "temperature": self._settings.temperature,
            "top_p": self._settings.top_p,
            "max_tokens": self._settings.max_tokens,
            "max_completion_tokens": self._settings.max_completion_tokens,
            "service_tier": self._service_tier if self._service_tier is not None else NOT_GIVEN,
        }

        # Messages, tools, tool_choice
        params.update(params_from_context)

        if self._fallback_user_message is not None:
            messages = params.get("messages") or []
            if not any(m.get("role") in ("user", "tool") for m in messages):
                params["messages"] = [
                    *messages,
                    {"role": "user", "content": self._fallback_user_message},
                ]

        params.update(self._settings.extra)

        return params

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
    ) -> str | None:
        """Run a one-shot, out-of-band (i.e. out-of-pipeline) inference with the given LLM context.

        Args:
            context: The LLM context containing conversation history.
            max_tokens: Optional maximum number of tokens to generate. If provided,
                overrides the service's default max_tokens/max_completion_tokens setting.
            system_instruction: Optional system instruction to use for this inference.
                If provided, overrides any system instruction in the context.

        Returns:
            The LLM's response as a string, or None if no response is generated.
        """
        effective_instruction = system_instruction or self._settings.system_instruction
        adapter = self.get_llm_adapter()
        invocation_params = adapter.get_llm_invocation_params(
            context,
            system_instruction=effective_instruction,
            convert_developer_to_user=not self.supports_developer_role,
        )

        # Build params using the same method as streaming completions
        params = self.build_chat_completion_params(invocation_params)

        # Override for non-streaming
        params["stream"] = False
        params.pop("stream_options", None)

        # Override max_tokens if provided
        if max_tokens is not None:
            # Use max_completion_tokens for newer models, fallback to max_tokens
            if "max_completion_tokens" in params:
                params["max_completion_tokens"] = max_tokens
            else:
                params["max_tokens"] = max_tokens

        # LLM completion
        response = await self._client.chat.completions.create(**params)

        return response.choices[0].message.content

    async def _bounded_chunks(self, chunk_iter, first_timeout: float | None):
        """Yield streamed chunks, raising ``TimeoutError`` if the stream stalls.

        The first chunk is bounded by ``first_timeout`` (what is left of
        ``first_chunk_timeout_secs`` after the request) and every later one by
        ``stream_idle_timeout_secs``; ``None`` leaves that wait unbounded.
        """
        timeout = first_timeout
        while True:
            try:
                if timeout is None:
                    chunk = await chunk_iter.__anext__()
                else:
                    chunk = await asyncio.wait_for(chunk_iter.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                return
            yield chunk
            timeout = self._stream_idle_timeout_secs

    @traced_llm
    async def _process_context(self, context: LLMContext):
        functions_list = []
        arguments_list = []
        tool_id_list = []
        func_idx = 0
        function_name = ""
        arguments = ""
        tool_call_id = ""

        # Reset pending function calls when processing a new context
        if self._pending_function_calls:
            logger.warning(
                f"{self}: discarding {len(self._pending_function_calls)} "
                "deferred calls never released by TTS"
            )
        self._pending_function_calls = []

        # Content generated in the current completion, accumulated so the
        # deferral decision below can ask whether any of it is speakable.
        generated_content = ""

        await self.start_ttfb_metrics()

        # Generate chat completions from LLMContext. The first-chunk deadline also
        # covers the request itself: a response whose headers never arrive would
        # otherwise wait for the HTTP client's read timeout.
        first_timeout = self._first_chunk_timeout_secs
        if self._first_chunk_hedge_after_secs is not None:
            # The first chunk is already in hand, so no first-chunk wait remains.
            chunk_stream = await self._first_responder(
                context, self._first_chunk_hedge_after_secs, first_timeout
            )
        elif first_timeout is None:
            chunk_stream = await self.get_chat_completions(context)
        else:
            loop = asyncio.get_running_loop()
            requested_at = loop.time()
            chunk_stream = await asyncio.wait_for(
                self.get_chat_completions(context), timeout=first_timeout
            )
            first_timeout = max(0.0, first_timeout - (loop.time() - requested_at))

        # Ensure stream and its async iterator are closed on cancellation/exception
        # to prevent socket leaks and uvloop crashes. Closing the iterator first
        # cascades cleanup through nested async generators (httpx/httpcore internals),
        # preventing uvloop's broken asyncgen finalizer from firing on Python 3.12+
        # (MagicStack/uvloop#699).
        @asynccontextmanager
        async def _closing(stream):
            chunk_iter = stream.__aiter__()
            try:
                yield chunk_iter
            finally:
                # Close the iterator first to cascade cleanup through
                # nested async generators (httpx/httpcore internals).
                if hasattr(chunk_iter, "aclose"):
                    await chunk_iter.aclose()
                # Then close the stream to release HTTP resources.
                if hasattr(stream, "close"):
                    await stream.close()
                elif hasattr(stream, "aclose"):
                    await stream.aclose()

        async with _closing(chunk_stream) as chunk_iter:
            async for chunk in self._bounded_chunks(chunk_iter, first_timeout):
                if chunk.usage:
                    cached_tokens = (
                        chunk.usage.prompt_tokens_details.cached_tokens
                        if chunk.usage.prompt_tokens_details
                        else None
                    )
                    reasoning_tokens = (
                        chunk.usage.completion_tokens_details.reasoning_tokens
                        if chunk.usage.completion_tokens_details
                        else None
                    )
                    tokens = LLMTokenUsage(
                        prompt_tokens=chunk.usage.prompt_tokens,
                        completion_tokens=chunk.usage.completion_tokens,
                        total_tokens=chunk.usage.total_tokens,
                        cache_read_input_tokens=cached_tokens,
                        reasoning_tokens=reasoning_tokens,
                    )
                    await self.start_llm_usage_metrics(tokens)

                if chunk.model and self.get_full_model_name() != chunk.model:
                    self.set_full_model_name(chunk.model)

                if chunk.choices is None or len(chunk.choices) == 0:
                    continue

                await self.stop_ttfb_metrics()

                if not chunk.choices[0].delta:
                    continue

                if chunk.choices[0].delta.tool_calls:
                    # We're streaming the LLM response to enable the fastest response times.
                    # For text, we just yield each chunk as we receive it and count on consumers
                    # to do whatever coalescing they need (eg. to pass full sentences to TTS)
                    #
                    # If the LLM is a function call, we'll do some coalescing here.
                    # If the response contains a function name, we'll yield a frame to tell consumers
                    # that they can start preparing to call the function with that name.
                    # We accumulate all the arguments for the rest of the streamed response, then when
                    # the response is done, we package up all the arguments and the function name and
                    # yield a frame containing the function name and the arguments.

                    tool_call = chunk.choices[0].delta.tool_calls[0]
                    if tool_call.index != func_idx:
                        functions_list.append(function_name)
                        arguments_list.append(arguments or "{}")
                        tool_id_list.append(tool_call_id)
                        function_name = ""
                        arguments = ""
                        tool_call_id = ""
                        func_idx += 1
                    if tool_call.function and tool_call.function.name:
                        function_name += tool_call.function.name
                        tool_call_id = tool_call.id
                    if tool_call.function and tool_call.function.arguments:
                        # Keep iterating through the response to collect all the argument fragments
                        arguments += tool_call.function.arguments
                elif chunk.choices[0].delta.content:
                    generated_content += chunk.choices[0].delta.content
                    await self._push_llm_text(chunk.choices[0].delta.content)

                # When gpt-4o-audio / gpt-4o-mini-audio is used for llm or stt+llm
                # we need to get LLMTextFrame for the transcript
                elif (
                    hasattr(chunk.choices[0].delta, "audio")
                    and chunk.choices[0].delta.audio
                    and chunk.choices[0].delta.audio.get("transcript")
                ):
                    await self.push_frame(LLMTextFrame(chunk.choices[0].delta.audio["transcript"]))

        # if we got a function name and arguments, check to see if it's a function with
        # a registered handler. If so, run the registered callback, save the result to
        # the context, and re-prompt to get a chat answer. If we don't have a registered
        # handler, raise an exception.
        if function_name:
            # added to the list as last function name and arguments not added to the list
            functions_list.append(function_name)
            arguments_list.append(arguments or "{}")
            tool_id_list.append(tool_call_id)

            function_calls = []

            for function_name, arguments, tool_id in zip(
                functions_list, arguments_list, tool_id_list
            ):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    logger.warning(f"{self}: Failed to parse function call arguments: {arguments}")
                    continue
                function_calls.append(
                    FunctionCallFromLLM(
                        context=context,
                        tool_call_id=tool_id,
                        function_name=function_name,
                        arguments=arguments,
                    )
                )

            # Send the info frame with function calls so that it can be traced by service_decorators
            await self.push_frame(
                FunctionCallsFromLLMInfoFrame(function_calls=function_calls),
                direction=FrameDirection.DOWNSTREAM,
            )

            # Defer function calls until after TTS only for speakable text.
            # Unspeakable content (whitespace, punctuation, markup) never
            # produces the BotStoppedSpeakingFrame that releases the
            # deferral, so it must not count as generated text.
            text_generated = has_alnum(generated_content)
            if generated_content and not text_generated:
                logger.info(
                    f"{self}: no speakable content in {len(generated_content)} chars of text; "
                    "running function calls without waiting for TTS"
                )
            if text_generated:
                self._pending_function_calls = function_calls
                logger.debug(
                    f"{self}: Deferring {len(function_calls)} function calls until after TTS"
                )
            else:
                logger.debug(f"{self}: Executing {len(function_calls)} function calls")
                await self.run_function_calls(function_calls)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames for LLM completion requests.

        Handles LLMContextFrame to trigger LLM completions.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        # Handle BotStoppedSpeakingFrame to execute pending function calls
        if isinstance(frame, BotStoppedSpeakingFrame):
            if self._pending_function_calls:
                logger.debug(
                    f"{self}: Executing {len(self._pending_function_calls)} deferred function calls after TTS"
                )
                await self.run_function_calls(self._pending_function_calls)
                self._pending_function_calls = []
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMContextFrame):
            try:
                await self.push_frame(LLMFullResponseStartFrame())
                await self.start_processing_metrics()
                await self._process_context(frame.context)
            except (httpx.TimeoutException, TimeoutError) as e:
                await self._call_event_handler("on_completion_timeout")
                await self.push_error(error_msg="LLM completion timeout", exception=e)
            except Exception as e:
                await self.push_error(error_msg=f"Error during completion: {e}", exception=e)
            finally:
                await self.stop_processing_metrics()
                await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)
