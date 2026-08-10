"""Deterministic test providers shipped for runtime and adapter development."""

from open_voice_agent.testing.fakes import CollectingAudioSink, FakeASR, FakeLLM, FakeTTS

__all__ = ["CollectingAudioSink", "FakeASR", "FakeLLM", "FakeTTS"]

