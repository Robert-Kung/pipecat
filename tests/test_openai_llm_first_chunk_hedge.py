#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""First-chunk hedging, against a real ``AsyncOpenAI`` client on a mock HTTP transport."""

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from loguru import logger
from openai import APIStatusError, AsyncOpenAI

from pipecat.frames.frames import FunctionCallsFromLLMInfoFrame, LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.base_llm import _retry_after_secs
from pipecat.services.openai.llm import OpenAILLMService

HEDGE, TOTAL = 0.2, 0.8
KEY, PROMPT, REPLY = "sk-sentinel-key", "提示詞哨兵", "您好，回答哨兵"
STALL = object()


def _sse(delta):
    chunk = {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "delta": delta}],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def _text(*parts):
    return [*(_sse({"content": p}) for p in parts), b"data: [DONE]\n\n"]


ANSWER = _text("您好，", "回答哨兵")
EMPTY = [b"data: [DONE]\n\n"]


class _Body(httpx.AsyncByteStream):
    """Plays bytes, floats (sleeps), STALL (never produces again) and exceptions."""

    def __init__(self, script):
        self.script, self.closed = script, False

    async def __aiter__(self):
        for step in self.script:
            if step is STALL:
                await asyncio.Event().wait()
            elif isinstance(step, float):
                await asyncio.sleep(step)
            elif isinstance(step, Exception):
                raise step
            else:
                yield step

    async def aclose(self):
        self.closed = True


class _Server:
    """Answers the n-th request with the n-th script; records times and bodies."""

    def __init__(self, *scripts):
        self.scripts, self.times, self.bodies = list(scripts), [], []
        self.cancelled = 0

    async def __call__(self, request):
        self.times.append(time.monotonic())
        script = self.scripts[len(self.times) - 1]
        if isinstance(script, httpx.Response):
            return script
        if isinstance(script, Exception):
            raise script
        if script is STALL:  # headers never arrive
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled += 1
        body = _Body(script)
        self.bodies.append(body)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)


def _status(code, **headers):
    return httpx.Response(code, headers=headers, json={"error": {"message": "nope"}})


def _service(server, **kwargs):
    client = AsyncOpenAI(
        api_key=KEY,
        base_url="http://llm.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
    )
    with patch.object(OpenAILLMService, "create_client", return_value=client):
        service = OpenAILLMService(
            settings=OpenAILLMService.Settings(model="m"),
            **{"first_chunk_timeout_secs": TOTAL, "first_chunk_hedge_after_secs": HEDGE, **kwargs},
        )
    service.frames, service.errors = [], []

    async def push_frame(frame, direction=FrameDirection.DOWNSTREAM):
        service.frames.append(frame)

    async def push_error(error_msg, exception=None):
        service.errors.append((error_msg, exception, time.monotonic()))

    service.push_frame, service.push_error = push_frame, push_error
    service.run_function_calls = AsyncMock()
    for name in (
        "start_processing_metrics",
        "stop_processing_metrics",
        "start_ttfb_metrics",
        "stop_ttfb_metrics",
        "start_llm_usage_metrics",
    ):
        setattr(service, name, AsyncMock())
    return service


def _context():
    return LLMContext(messages=[{"role": "user", "content": PROMPT}])


@pytest.fixture(scope="module", autouse=True)
def _warm_sdk():
    """The SDK's first request in a process does ~0.1 s of one-off setup, near HEDGE."""
    asyncio.run(_run(_service(_Server(ANSWER), first_chunk_hedge_after_secs=None)))


@pytest.fixture
def hedge_logs():
    lines = []
    sink = logger.add(
        lambda m: lines.append(str(m)),
        level="INFO",
        filter=lambda r: "first-chunk hedge" in r["message"],
    )
    yield lines
    logger.remove(sink)


async def _run(service):
    """One turn; returns the spoken text and asserts nothing is left running."""
    before = asyncio.all_tasks()
    await asyncio.wait_for(
        service.process_frame(LLMContextFrame(context=_context()), FrameDirection.DOWNSTREAM), 3
    )
    await service._finish_hedge_cleanup()
    # The SDK leaves its exhausted SSE generators to the loop's asyncgen finalizer,
    # hedged or not; give those a moment so only tasks of ours could remain.
    await asyncio.sleep(0.02)
    assert asyncio.all_tasks() == before
    return "".join(f.text for f in service.frames if isinstance(f, LLMTextFrame))


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled", [STALL, [STALL]], ids=["before-headers", "after-headers"])
async def test_stalled_first_request_is_answered_by_the_hedge(stalled, hedge_logs):
    server = _Server(stalled, ANSWER)
    service = _service(server)
    assert await _run(service) == REPLY
    assert not service.errors and len(server.times) == 2
    assert HEDGE * 0.9 <= server.times[1] - server.times[0] < TOTAL
    assert all(b.closed for b in server.bodies)
    assert server.cancelled == (1 if stalled is STALL else 0)
    [line] = hedge_logs
    assert "reason=slow" in line and "outcome=hedge_won" in line


@pytest.mark.asyncio
async def test_slow_first_request_still_wins(hedge_logs):
    server = _Server([HEDGE * 2, *ANSWER], [STALL])
    service = _service(server)
    assert await _run(service) == REPLY
    assert not service.errors and len(server.times) == 2
    assert all(b.closed for b in server.bodies)
    assert "outcome=first_won" in hedge_logs[0]


@pytest.mark.asyncio
async def test_prompt_first_request_is_not_hedged(hedge_logs):
    server = _Server(ANSWER)
    service = _service(server)
    assert await _run(service) == REPLY
    assert len(server.times) == 1 and not hedge_logs


@pytest.mark.asyncio
async def test_both_stalled_time_out_once_at_the_total_bound(hedge_logs):
    server = _Server(STALL, [STALL])
    service = _service(server)
    assert await _run(service) == ""
    [(message, exception, at)] = service.errors
    assert message == "LLM completion timeout" and isinstance(exception, TimeoutError)
    # The slack stays below HEDGE: a bound restarted at the hedge would end at HEDGE + TOTAL.
    assert TOTAL * 0.9 <= at - server.times[0] < TOTAL + HEDGE * 0.8
    assert server.cancelled == 1 and server.bodies[0].closed
    assert "outcome=failed" in hedge_logs[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,delay,reason",
    [
        (httpx.ConnectError("boom"), 0.05, "connection"),
        ([httpx.RemoteProtocolError("dropped")], 0.05, "connection"),
        (_status(503), 0.05, "http_5xx"),
        (_status(429), 0.05, "http_429"),
        (_status(429, **{"retry-after": "0.2"}), 0.2, "http_429"),
        (_status(429, **{"retry-after-ms": "200"}), 0.2, "http_429"),
    ],
    ids=["connect", "drop-after-headers", "503", "429", "429-short-wait", "429-short-wait-ms"],
)
async def test_recoverable_failure_is_retried_once_after_a_short_wait(
    failure, delay, reason, hedge_logs, monkeypatch
):
    monkeypatch.setattr("pipecat.services.openai.base_llm._HEDGE_RETRY_DELAY_SECS", 0.05)
    server = _Server(failure, ANSWER)
    service = _service(server, first_chunk_hedge_after_secs=0.6)
    assert await _run(service) == REPLY
    assert not service.errors and len(server.times) == 2
    assert server.times[1] - server.times[0] >= delay * 0.9
    assert f"reason={reason}" in hedge_logs[0] and "outcome=hedge_won" in hedge_logs[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        _status(401),
        _status(400),
        _status(429, **{"retry-after": "10"}),
        [b'data: {"error": {"message": "overloaded"}}\n\n'],
    ],
    ids=["401", "400", "429-long-wait", "error-event-in-stream"],
)
async def test_other_failures_go_straight_to_the_error_path(failure, hedge_logs):
    server = _Server(failure)
    service = _service(server)
    started = time.monotonic()
    assert await _run(service) == ""
    [(message, _, at)] = service.errors
    assert message.startswith("Error during completion") and at - started < HEDGE
    assert len(server.times) == 1 and not hedge_logs


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [0, 1], ids=["first-fails", "hedge-fails"])
async def test_one_failure_while_both_run_waits_for_the_other(failing):
    failed, answered = [HEDGE * 1.5, httpx.ReadError("x")], [HEDGE * 2.5, *ANSWER]
    if failing == 1:
        failed = _status(503)
    server = _Server(*((failed, answered) if failing == 0 else (answered, failed)))
    service = _service(server, first_chunk_timeout_secs=TOTAL * 2)
    assert await _run(service) == REPLY
    assert not service.errors and len(server.times) == 2


@pytest.mark.asyncio
async def test_two_failures_report_the_later_one_at_once(hedge_logs, monkeypatch):
    monkeypatch.setattr("pipecat.services.openai.base_llm._HEDGE_RETRY_DELAY_SECS", 0.01)
    server = _Server(httpx.ConnectError("boom"), _status(503))
    service = _service(server)
    await _run(service)
    [(_, exception, at)] = service.errors
    assert isinstance(exception, APIStatusError) and exception.status_code == 503
    assert at - server.times[0] < TOTAL / 2 and len(server.times) == 2
    assert "APIConnectionError" in hedge_logs[0] and "InternalServerError" in hedge_logs[0]


@pytest.mark.asyncio
async def test_stall_after_the_first_chunk_is_not_hedged(hedge_logs):
    server = _Server([_sse({"content": "您好"}), STALL])
    service = _service(server, stream_idle_timeout_secs=HEDGE * 2)
    assert await _run(service) == "您好"
    assert [m for m, *_ in service.errors] == ["LLM completion timeout"]
    assert len(server.times) == 1 and server.bodies[0].closed and not hedge_logs


@pytest.mark.asyncio
async def test_empty_reply_without_a_hedge_stays_an_empty_reply():
    server = _Server(EMPTY)
    service = _service(server)
    assert await _run(service) == ""
    assert not service.errors and len(server.times) == 1


@pytest.mark.asyncio
async def test_empty_stream_loses_while_the_other_runs(hedge_logs):
    server = _Server([HEDGE * 2.5, *ANSWER], EMPTY)
    service = _service(server)
    assert await _run(service) == REPLY
    server = _Server([HEDGE * 1.5, *EMPTY], EMPTY)
    service = _service(server)
    assert await _run(service) == ""
    assert not service.errors and all(b.closed for b in server.bodies)
    assert ["outcome=failed errors=empty" in line for line in hedge_logs] == [False, True]


@pytest.mark.asyncio
async def test_empty_stream_and_a_stalled_one_is_a_timeout(hedge_logs):
    server = _Server([HEDGE * 1.5, *EMPTY], [STALL])
    service = _service(server)
    assert await _run(service) == ""
    assert [m for m, *_ in service.errors] == ["LLM completion timeout"]
    # Not "errors=empty": that means both replies were empty, which is no error.
    assert "outcome=failed errors=TimeoutError,empty" in hedge_logs[0]
    assert all(b.closed for b in server.bodies)


@pytest.mark.asyncio
async def test_two_first_chunks_at_once_speak_once_and_close_the_loser():
    gate, loser_closed = asyncio.Event(), asyncio.Event()

    class _Gated(_Body):
        async def __aiter__(self):
            await gate.wait()
            yield ANSWER[0]
            # The winner only finishes once the loser is closed.
            await asyncio.wait_for(loser_closed.wait(), 1)
            yield ANSWER[1]
            yield ANSWER[2]

        async def aclose(self):
            await super().aclose()
            loser_closed.set()

    bodies = [_Gated([]), _Gated([])]
    server = _Server(
        *(
            httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=b)
            for b in bodies
        )
    )
    service = _service(server, stream_idle_timeout_secs=2.0)
    asyncio.get_running_loop().call_later(HEDGE * 2, gate.set)
    assert await _run(service) == REPLY
    assert not service.errors and all(b.closed for b in bodies)


@pytest.mark.asyncio
async def test_tool_call_in_the_first_chunk_runs_once():
    call = {
        "tool_calls": [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q": 1}'},
            }
        ]
    }
    server = _Server([STALL], [_sse(call), b"data: [DONE]\n\n"])
    service = _service(server)
    await _run(service)
    [info] = [f for f in service.frames if isinstance(f, FunctionCallsFromLLMInfoFrame)]
    [fc] = info.function_calls
    assert (fc.function_name, fc.tool_call_id, fc.arguments) == ("lookup", "call_1", {"q": 1})
    service.run_function_calls.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("when,requests", [(HEDGE / 2, 1), (HEDGE * 2, 2)])
async def test_cancellation_closes_everything_and_never_hedges_later(when, requests, hedge_logs):
    server = _Server([STALL], STALL)
    service = _service(server)
    before = asyncio.all_tasks()
    turn = asyncio.create_task(service._process_context(_context()))
    await asyncio.sleep(when)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await service.cleanup()
    assert asyncio.all_tasks() == before
    await asyncio.sleep(HEDGE)
    assert len(server.times) == requests and server.bodies[0].closed
    assert server.cancelled == requests - 1
    assert [("outcome=cancelled" in line) for line in hedge_logs] == [True] * (requests - 1)


@pytest.mark.asyncio
async def test_cancellation_during_the_retry_wait_sends_nothing_more(hedge_logs):
    server = _Server(_status(503), ANSWER)
    service = _service(server, first_chunk_timeout_secs=2.0)
    turn = asyncio.create_task(service._process_context(_context()))
    await asyncio.sleep(HEDGE)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.sleep(0.6)
    assert len(server.times) == 1 and not hedge_logs


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [ANSWER, [STALL], _status(500)])
async def test_hedge_log_carries_no_content(second, hedge_logs):
    await _run(_service(_Server([STALL], second)))
    [line] = hedge_logs
    assert not any(s in line for s in (KEY, PROMPT, "哨兵", "nope"))


@pytest.mark.asyncio
async def test_run_inference_keeps_the_sdk_retries():
    reply = httpx.Response(
        200,
        json={
            "id": "c",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "摘要"},
                }
            ],
        },
    )
    server = _Server(_status(503, **{"retry-after-ms": "1"}), reply)
    assert await _service(server).run_inference(_context()) == "摘要"
    assert len(server.times) == 2


@pytest.mark.parametrize(
    "headers,wait",
    [({}, None), ({"retry-after": "1.5"}, 1.5), ({"retry-after": "soon"}, None)],
)
def test_retry_after_seconds(headers, wait):
    assert _retry_after_secs(httpx.Headers(headers)) == wait


def test_retry_after_date():
    at = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    assert 25 < _retry_after_secs(httpx.Headers({"retry-after": at})) <= 30


@pytest.mark.parametrize("total", [None, HEDGE])
def test_hedge_needs_a_longer_total_bound(total):
    with pytest.raises(ValueError):
        _service(_Server(), first_chunk_timeout_secs=total)


@pytest.mark.asyncio
async def test_off_by_default_keeps_one_request_and_the_sdk_retries():
    server = _Server(_status(503, **{"retry-after-ms": "1"}), [HEDGE * 2, *ANSWER])
    service = _service(server, first_chunk_hedge_after_secs=None)
    assert await _run(service) == REPLY
    assert len(server.times) == 2
