"""One non-streaming conversation at a time on a local OpenAI-compatible server."""

import asyncio
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from monitoring.metrics import Metrics
from monitoring.tracing import step
from reliability.circuit_breaker import CircuitBreaker, ExecutionTimeout
from serving.batcher import BackendBusy, BackendFailure
from serving.tensor import BackendKind


class Message(BaseModel, extra="forbid"):
    role: Literal["system", "user", "assistant"]
    content: str = Field(pattern=r"\S", max_length=4096)


class ChatRequest(BaseModel, extra="forbid"):
    messages: list[Message] = Field(min_length=1, max_length=32)
    max_tokens: int = Field(default=128, strict=True, ge=1, le=1024)


class Completion(BaseModel):
    content: str = Field(pattern=r"\S", max_length=65536)
    finish_reason: Literal["stop", "length"]


class LLMBackend:
    def __init__(self, client: httpx.AsyncClient, model: str, timeout: float, metrics: Metrics):
        self.client = client
        self.model = model
        self.timeout = timeout
        self.metrics = metrics
        self.breaker = CircuitBreaker(threshold=3, cooldown=30)
        self.busy = False

    async def complete(self, body: ChatRequest) -> Completion:
        if self.busy:
            raise BackendBusy
        loop = asyncio.get_running_loop()
        started = loop.time()
        self.breaker.start(started)
        self.busy = True
        outcome = "failure"
        try:
            with step("execute", backend=BackendKind.LOCAL_LLM.value):
                cutoff = started + self.timeout
                async with asyncio.timeout_at(cutoff):
                    # Reuse connections without forwarding cookies from a previous tenant.
                    request = httpx.Request(
                        "POST",
                        self.client.base_url.join("chat/completions"),
                        json={"model": self.model, "stream": False, **body.model_dump()},
                    )
                    response = await self.client.send(request)
                    response.raise_for_status()
                    [choice] = response.json()["choices"]
                    message = choice["message"]
                    if message["role"] != "assistant":
                        raise ValueError("Expected an assistant reply")
                    result = Completion(
                        content=message["content"], finish_reason=choice["finish_reason"]
                    )
                    # Synchronous decoding can finish before the timeout callback gets a turn.
                    if loop.time() >= cutoff:
                        raise TimeoutError
        except asyncio.CancelledError:
            # A caller leaving cannot decide the outcome of a recovery probe.
            outcome = "cancelled"
            if self.breaker.state == "half_open":
                self.breaker.state = "open"
            raise
        except (TimeoutError, httpx.TimeoutException):
            outcome = "timeout"
            self.breaker.fail(loop.time())
            raise ExecutionTimeout from None
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            self.breaker.fail(loop.time())
            raise BackendFailure from None
        else:
            outcome = "success"
            self.breaker.succeed()
            return result
        finally:
            self.busy = False
            self.metrics.executions[BackendKind.LOCAL_LLM, outcome] += 1
            self.metrics.execution_time.observe(loop.time() - started)
