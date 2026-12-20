import asyncio

import pytest

from open_voice_agent.runtime.provider_lifecycle import (
    ProviderBinding,
    ProviderCloseError,
    ProviderContractError,
    ProviderLifecycleManager,
    ProviderLifecycleState,
)
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.runtime.session import SessionRuntime
from open_voice_agent.testing import CollectingAudioSink, FakeLLM, FakeTTS


class LifecycleProvider:
    def __init__(
        self,
        stage: ProviderStage,
        events: list[str],
        *,
        warmup: bool = True,
        async_close: bool = True,
        warmup_failures: int = 0,
        close_error: str | None = None,
    ) -> None:
        self.capabilities = ProviderCapabilities(
            stage=stage,
            streaming_input=False,
            streaming_output=False,
            cancellation=CancellationMode.COOPERATIVE,
            warmup=warmup,
            async_close=async_close,
        )
        self._stage = stage
        self._events = events
        self._warmup_failures = warmup_failures
        self._close_error = close_error

    async def warmup(self) -> None:
        self._events.append(f"warm:{self._stage.value}")
        if self._warmup_failures:
            self._warmup_failures -= 1
            raise RuntimeError(f"{self._stage.value} warmup failed")

    async def aclose(self) -> None:
        self._events.append(f"close:{self._stage.value}")
        if self._close_error is not None:
            raise RuntimeError(self._close_error)


class WarmAsrProvider(LifecycleProvider):
    def __init__(self, events: list[str]) -> None:
        super().__init__(ProviderStage.ASR, events)

    async def transcribe(self, audio: bytes) -> str:
        return "hello"


def bindings(
    events: list[str],
    *,
    owned: bool = True,
    close_errors: dict[ProviderStage, str] | None = None,
) -> tuple[ProviderBinding, ...]:
    close_errors = close_errors or {}
    return tuple(
        ProviderBinding(
            stage,
            LifecycleProvider(stage, events, close_error=close_errors.get(stage)),
            owned=owned,
        )
        for stage in (ProviderStage.ASR, ProviderStage.LLM, ProviderStage.TTS)
    )


def test_warmup_and_reverse_close_are_ordered_and_idempotent() -> None:
    async def scenario() -> None:
        events: list[str] = []
        lifecycle = ProviderLifecycleManager(bindings(events))

        assert lifecycle.state is ProviderLifecycleState.CREATED
        with pytest.raises(RuntimeError, match="requires warmup"):
            lifecycle.require_ready()

        await asyncio.gather(lifecycle.warmup(), lifecycle.warmup())
        lifecycle.require_ready()
        assert lifecycle.state is ProviderLifecycleState.READY
        assert events == ["warm:asr", "warm:llm", "warm:tts"]

        await asyncio.gather(lifecycle.aclose(), lifecycle.aclose())
        assert lifecycle.state is ProviderLifecycleState.CLOSED
        assert events == [
            "warm:asr",
            "warm:llm",
            "warm:tts",
            "close:tts",
            "close:llm",
            "close:asr",
        ]
        with pytest.raises(RuntimeError, match="closed"):
            await lifecycle.warmup()

    asyncio.run(scenario())


def test_borrowed_providers_are_not_closed() -> None:
    async def scenario() -> None:
        events: list[str] = []
        lifecycle = ProviderLifecycleManager(bindings(events, owned=False))

        await lifecycle.warmup()
        await lifecycle.aclose()

        assert events == ["warm:asr", "warm:llm", "warm:tts"]

    asyncio.run(scenario())


def test_warmup_retry_keeps_already_completed_stages() -> None:
    async def scenario() -> None:
        events: list[str] = []
        lifecycle = ProviderLifecycleManager(
            (
                ProviderBinding(
                    ProviderStage.ASR, LifecycleProvider(ProviderStage.ASR, events)
                ),
                ProviderBinding(
                    ProviderStage.LLM,
                    LifecycleProvider(ProviderStage.LLM, events, warmup_failures=1),
                ),
                ProviderBinding(
                    ProviderStage.TTS, LifecycleProvider(ProviderStage.TTS, events)
                ),
            )
        )

        with pytest.raises(RuntimeError, match="llm warmup failed"):
            await lifecycle.warmup()
        assert lifecycle.state is ProviderLifecycleState.CREATED

        await lifecycle.warmup()

        assert lifecycle.state is ProviderLifecycleState.READY
        assert events == ["warm:asr", "warm:llm", "warm:llm", "warm:tts"]

    asyncio.run(scenario())


def test_close_attempts_every_provider_before_reporting_failures() -> None:
    async def scenario() -> None:
        events: list[str] = []
        lifecycle = ProviderLifecycleManager(
            bindings(
                events,
                close_errors={
                    ProviderStage.TTS: "tts close failed",
                    ProviderStage.ASR: "asr close failed",
                },
            )
        )
        await lifecycle.warmup()

        with pytest.raises(ProviderCloseError) as captured:
            await lifecycle.aclose()

        assert events[-3:] == ["close:tts", "close:llm", "close:asr"]
        assert [(failure.stage, failure.error) for failure in captured.value.failures] == [
            (ProviderStage.TTS, "tts close failed"),
            (ProviderStage.ASR, "asr close failed"),
        ]
        assert lifecycle.state is ProviderLifecycleState.CLOSED

    asyncio.run(scenario())


def test_invalid_provider_contracts_fail_during_configuration() -> None:
    events: list[str] = []
    asr = LifecycleProvider(ProviderStage.ASR, events)

    with pytest.raises(ProviderContractError, match="duplicated"):
        ProviderLifecycleManager(
            (
                ProviderBinding(ProviderStage.ASR, asr),
                ProviderBinding(ProviderStage.ASR, asr),
            )
        )

    with pytest.raises(ProviderContractError, match="declares stage asr"):
        ProviderLifecycleManager((ProviderBinding(ProviderStage.LLM, asr),))

    with pytest.raises(ProviderContractError, match="has no capabilities"):
        ProviderLifecycleManager((ProviderBinding(ProviderStage.ASR, object()),))


def test_declared_optional_methods_must_exist() -> None:
    class MissingOptionalMethods:
        capabilities = ProviderCapabilities(
            stage=ProviderStage.ASR,
            streaming_input=False,
            streaming_output=False,
            cancellation=CancellationMode.NONE,
            warmup=True,
            async_close=True,
        )

    with pytest.raises(ProviderContractError, match=r"warmup without warmup\(\)"):
        ProviderLifecycleManager(
            (ProviderBinding(ProviderStage.ASR, MissingOptionalMethods()),)
        )

    MissingOptionalMethods.capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=False,
        streaming_output=False,
        cancellation=CancellationMode.NONE,
        async_close=True,
    )
    with pytest.raises(ProviderContractError, match=r"async_close without aclose\(\)"):
        ProviderLifecycleManager(
            (ProviderBinding(ProviderStage.ASR, MissingOptionalMethods()),)
        )


def test_session_requires_warmup_and_closes_owned_providers() -> None:
    async def scenario() -> None:
        events: list[str] = []
        runtime = SessionRuntime(
            "session-lifecycle",
            asr=WarmAsrProvider(events),
            llm=FakeLLM(["hi"]),
            tts=FakeTTS(),
            audio_sink=CollectingAudioSink(),
            own_providers=True,
        )

        with pytest.raises(RuntimeError, match="requires warmup"):
            runtime.start_round("round-before-warmup", b"pcm")

        await runtime.warmup()
        result = await runtime.start_round("round-ready", b"pcm")
        await runtime.close()

        assert result.response_text == "hi"
        assert events == ["warm:asr", "close:asr"]

    asyncio.run(scenario())
