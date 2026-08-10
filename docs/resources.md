# Existing Resources and Boundaries

## Reusable with license verification

| Resource | Intended use |
|---|---|
| `trtc/realtime-ai` | behavior comparison for WebSocket and existing provider adapters; do not import as a dependency |
| `trtc/voice-agent` | security, observability and load-test ideas; verify claims with runtime evidence |
| `asr/Fun-ASR` | optional Apache-2.0 local ASR provider/sidecar |
| `infra/media-pipeline` | MIT state-machine, validation and test-organization patterns for offline workflows |
| Silero VAD | independently integrated VAD model after version/license pinning |

## Ideas only until provenance is repaired

| Resource | Reason |
|---|---|
| `asr/latency_detection` | useful latency methodology but no root license |
| `asr/trans_eval_report` | useful scenarios but test-data provenance and root license need review |
| `asr/voice-isolator` | useful denoise/diarization experiments but no root license |

## Explicitly excluded

- TRTC transport, SDK, accounts and cloud resources;
- `ffvoice-engine`;
- partner-owned VoxFlow resources;
- former `trtc-ai` source, internal protocols, infrastructure and constants;
- credentials, private audio, customer data and historical release identity.

The presence of an environment-variable name or adapter in another repository does not prove that an API credential, quota, account, deployment, or model is currently available.

