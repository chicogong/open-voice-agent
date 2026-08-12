# 30-day decision memo

**Status:** decision input, not an approved backlog  
**Snapshot:** 2026-08-12  
**Decision owner:** project leader

This memo compares three mutually exclusive primary investments for the next
30 days. It does not authorize implementation and does not replace the
[canonical roadmap](roadmap.md).

## Decision context

The private repository has a tested cascade core, replaceable provider
contracts, typed configuration and events, deterministic replay, VAD
evaluation, and a browser protocol. The largest missing evidence is no longer
whether those pieces can be unit-tested. It is whether a new user can install
the project, hear a useful conversation, interrupt it correctly on physical
audio routes, and understand the evidence without maintainer help.

The general framework space is already strong. LiveKit documents configurable
turn detection and adaptive interruption, Pipecat provides a composable pipeline
and broad service integrations, and the OpenAI Agents SDK provides an
opinionated STT-to-workflow-to-TTS pipeline with streamed lifecycle events.
Open Voice Agent should therefore not compete on provider count or framework
breadth. Its credible wedge is a small local-first cascade with observable
playback truth, reproducible interruption behavior, and evidence whose device,
model, privacy, and provenance limits are explicit.

Sources: [LiveKit turn handling](https://docs.livekit.io/agents/logic/turns/),
[Pipecat quickstart](https://docs.pipecat.ai/pipecat/get-started/quickstart),
[Pipecat events](https://docs.pipecat.ai/api-reference/server/events/overview),
and [OpenAI voice pipeline](https://openai.github.io/openai-agents-python/voice/pipeline/).
The broader comparison is in the [open-source landscape](open-source-landscape.md).

## Option A — public proof and real-device experience (recommended)

**User value.** A developer can discover the project, complete one local setup,
hold and interrupt a spoken exchange, and understand what was and was not
validated in less than 20 minutes.

**Difference from mainstream projects.** The deliverable is not another
provider catalog. It is a compact, inspectable reference experience backed by
named physical-route evidence and honest playback/interruption accounting.

**Thirty-day scope.** Perform a public-release, privacy, provenance, and license
review; make one local demo path polished and repeatable; record a short demo;
exercise macOS built-in audio, a wired headset, and a Bluetooth route against
clean speech, noise, short utterances, backchannels, and barge-in; recruit three
external setup testers; publish aggregate reports without private audio. Making
the repository public remains a gated decision, not an automatic task.

**Required validation.** A fresh-machine setup completes within 20 minutes;
three named physical routes each run at least ten scripted scenarios; reports
include false starts, misses, endpoint P95, stale-audio-after-cancel counts, and
exact hardware/model identity; all three external testers finish without a
maintainer operating their shell; the release scan finds no credential,
internal-reference, private-audio, branding, or model-redistribution issue.

**Risk.** Demo polish can displace engineering, real rooms and Bluetooth are
variable, and public review can reveal provenance or security work that cannot
be fixed inside 30 days.

**Effort.** 18–24 person-days: roughly one week for release/setup gates, one for
device evidence, one for demo and external users, and one for blocker-only
fixes and publication.

**Stop condition.** Stop publication if provenance or privacy cannot be proven,
setup remains over 30 minutes after two correction cycles, a severe physical
audio defect invalidates the demo, or fewer than three independent testers can
complete it. The valid output in that case is a documented hold decision and
the evidence, not a forced public release.

## Option B — finish M1 foundational engineering

**User value.** Adapter authors get a more stable public API, clearer failure
semantics, and less transport-specific code to understand.

**Difference from mainstream projects.** Typed configuration, events, and
lifecycle alone are not differentiated: mature projects already expose similar
abstractions. This route matters only if it produces unusually strict
cancellation, playback, and provider-conformance guarantees.

**Thirty-day scope.** Add provider-owned typed adapter configuration; finish
typed stream-cleanup and lifecycle-failure events; separate browser session,
protocol, server, and security concerns; separate CLI parsing from commands;
publish compatibility/deprecation rules; add a provider conformance kit. Do not
add a second framework or broaden provider count as a substitute for evidence.

**Required validation.** Third-party ASR, LLM, and TTS examples use documented
imports only; cancellation/fault tests prove no provider-task leaks; public API
snapshots identify intentional changes; branch-aware coverage stays at least
90%; WebSocket v1 golden messages remain unchanged.

**Risk.** The work is mostly invisible to users, can trigger architecture churn,
and may optimize abstractions before real-device failures reveal the right
boundary.

**Effort.** 20–25 person-days.

**Stop condition.** Stop if the route causes more than 20% public API churn
without a real external adapter, does not materially reduce browser/CLI
coupling, or uncovers a physical-device blocker that the plan has no way to
measure.

## Option C — turn-taking evidence product

**User value.** A developer can choose and tune VAD/turn policy using held-out
measurements instead of listening to a few favorable clips.

**Difference from mainstream projects.** The asset is a reproducible,
privacy-aware evaluation method tied to playback truth, not a novel VAD model.
It complements projects that already expose rich turn controls by making local
trade-offs auditable.

**Thirty-day scope.** Collect a small consented private device corpus; freeze
train/tune/evaluation partitions; benchmark current dynamic VAD profiles across
multiple routes and acoustic scenarios; add stage-latency and cancellation
fault evidence; publish aggregate findings and a minimal comparison demo. Do
not redistribute private audio or tune thresholds on the evaluation partition.

**Required validation.** Corpus manifests record consent, device, route, room,
model hash, and labels; a blind review checks a sample of labels; the held-out
report includes false starts, misses, onset/endpoint P50/P95/P99, interruption
success, and stale playback; reruns reproduce the same aggregate result within
documented tolerance.

**Risk.** Consent and labeling are expensive, a small corpus can overfit, and
good benchmark results may be less useful to a first-time user than a working
demo.

**Effort.** 18–26 person-days.

**Stop condition.** Stop claims of generalization if there are fewer than 30
reviewed utterances across three physical routes, profile differences are not
repeatable, the held-out result does not improve a named metric, or privacy
prevents even aggregate publication.

## Recommendation and decision gates

Choose **Option A** as the primary milestone. Freeze foundational changes except
for P0/P1 defects discovered by setup and physical-device evidence; borrow only
the minimum measurement work from Option C needed to make the demo credible.
This is one route with supporting gates, not three parallel roadmaps.

The reason is uncertainty reduction: the repository already has strong
source/test evidence, while public onboarding and physical-device usefulness
remain unproven. Another month of abstraction work cannot answer whether the
project is valuable to someone outside its author.

| Date | Continue only if | Otherwise |
| --- | --- | --- |
| Day 7 | privacy/license review is clean and fresh setup is under 30 minutes | hold publication and fix only release blockers |
| Day 14 | three physical routes produce reproducible reports with no unexplained stale playback | switch the remaining time to defect isolation and evidence |
| Day 30 | setup is under 20 minutes, three external users complete the demo, and release scan is clean | keep the repository private and publish an internal hold decision |

## Current release judgment

Keep the PR **Draft**, the repository **private**, and the version **pre-alpha**.
The existing CI and synthetic/model evidence are sufficient to continue, but
not sufficient for a public-release or real-device claim. A public repository
becomes reasonable only after Option A's privacy, onboarding, external-user,
and physical-route gates pass. Public hosting remains out of scope; the current
loopback browser server is not a production deployment surface.

For evidence boundaries and commands, see [Testing](testing.md) and
[Security](../SECURITY.md).
