"""Reproducible evaluation inputs and provenance contracts."""

from open_voice_agent.evaluation.replay_manifest import (
    REPLAY_MANIFEST_SCHEMA_VERSION,
    CorpusMetadata,
    ReplayAudioSource,
    ReplayCase,
    ReplayExpectation,
    ReplayManifest,
    ReplayManifestError,
    SpeechInterval,
    load_replay_manifest,
    verify_replay_audio,
)
from open_voice_agent.evaluation.scenario_benchmark import (
    PercentileStats,
    ScenarioBenchmarkConfig,
    ScenarioBenchmarkSummary,
    build_scenario_suite,
    format_benchmark_json,
    format_benchmark_markdown,
    run_scenario_benchmark,
)
from open_voice_agent.evaluation.vad_metrics import (
    VadQualityMetrics,
    evaluate_vad_segments,
    summarize_vad_quality,
)

__all__ = [
    "REPLAY_MANIFEST_SCHEMA_VERSION",
    "CorpusMetadata",
    "PercentileStats",
    "ReplayAudioSource",
    "ReplayCase",
    "ReplayExpectation",
    "ReplayManifest",
    "ReplayManifestError",
    "ScenarioBenchmarkConfig",
    "ScenarioBenchmarkSummary",
    "SpeechInterval",
    "VadQualityMetrics",
    "build_scenario_suite",
    "evaluate_vad_segments",
    "format_benchmark_json",
    "format_benchmark_markdown",
    "load_replay_manifest",
    "run_scenario_benchmark",
    "summarize_vad_quality",
    "verify_replay_audio",
]
