from dataclasses import FrozenInstanceError

import pytest

from open_voice_agent.asr import SherpaOnnxRecognizer, StreamingAsrProvider
from open_voice_agent.llm import OllamaStreamingLlm
from open_voice_agent.runtime import (
    AsyncCloseableProvider,
    CancellationMode,
    LLMProvider,
    ProviderCapabilities,
    ProviderStage,
    TTSProvider,
    UtteranceASRProvider,
    WarmableProvider,
)
from open_voice_agent.testing import FakeASR, FakeLLM, FakeTTS
from open_voice_agent.tts import KokoroStreamingTts


def test_fake_providers_conform_to_typed_stage_contracts() -> None:
    asr = FakeASR("hello")
    llm = FakeLLM(["hello"])
    tts = FakeTTS()

    assert isinstance(asr, UtteranceASRProvider)
    assert isinstance(llm, LLMProvider)
    assert isinstance(tts, TTSProvider)
    assert asr.capabilities.stage is ProviderStage.ASR
    assert llm.capabilities.stage is ProviderStage.LLM
    assert tts.capabilities.stage is ProviderStage.TTS


def test_real_adapters_publish_their_observed_capabilities_without_loading_models() -> None:
    ollama = OllamaStreamingLlm()

    assert isinstance(ollama, LLMProvider)
    assert isinstance(ollama, WarmableProvider)
    assert not isinstance(ollama, AsyncCloseableProvider)
    assert ollama.capabilities == ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        warmup=True,
        metrics=True,
    )
    assert SherpaOnnxRecognizer.capabilities.sample_rates == (16_000,)
    assert SherpaOnnxRecognizer.capabilities.languages == ("zh", "en")
    assert KokoroStreamingTts.capabilities.sample_rates == (24_000,)
    assert KokoroStreamingTts.capabilities.languages == ("zh", "en")


def test_streaming_asr_provider_contract_requires_factory_and_capabilities() -> None:
    class Provider:
        capabilities = SherpaOnnxRecognizer.capabilities

        def create_stream(self):
            return object()

    assert isinstance(Provider(), StreamingAsrProvider)


@pytest.mark.parametrize(
    "changes",
    [
        {"languages": ("en", "")},
        {"languages": ("en", "en")},
        {"sample_rates": (0,)},
        {"sample_rates": (16_000, 16_000)},
    ],
)
def test_capabilities_reject_ambiguous_metadata(changes: dict[str, object]) -> None:
    values = {
        "stage": ProviderStage.ASR,
        "streaming_input": True,
        "streaming_output": True,
        "cancellation": CancellationMode.COOPERATIVE,
        **changes,
    }
    with pytest.raises(ValueError):
        ProviderCapabilities(**values)  # type: ignore[arg-type]


def test_capabilities_are_immutable() -> None:
    capabilities = FakeLLM.capabilities

    with pytest.raises(FrozenInstanceError):
        capabilities.metrics = True  # type: ignore[misc]
