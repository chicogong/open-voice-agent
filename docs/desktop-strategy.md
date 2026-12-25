# Xiao O · Desktop strategy and release gates

**Build 9** · [单框交互、语音指令与本机诊断](assistant-build9.md)。历史版本截图和操作说明见下文。

**Build 8 desktop update.** [Assistant-first product direction and acceptance](assistant-build8.md) · [Nine upstream implementations and reuse decisions](assistant-research.md). Earlier entries retain their original scope.

Decision for the v0.4 development cycle, December 2026. The [roadmap](roadmap.md) owns milestone order. The August decision memo and December voice-stack RFC remain historical inputs. A target below is not a measured result.

## Who and why

Start with a Chinese-speaking developer or creator using an unfamiliar Mac application. They should be able to ask “导出在哪里？”, see the control in place, change their mind mid-answer and continue without leaving the application. The first measure of success is completing the intended step without returning to a chat window. Keep Studio as the developer diagnostics surface. Keep the Python runtime reusable and the Mac UI in this repository.

[Skydive's public interaction model](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) informs quick summon, typed and spoken turns, pointing, correction and immediate stop. Implement Xiao O independently. The differentiators to test are local processing, mixed Mandarin and technical English, provider choice and evidence that obsolete answers and actions are suppressed. Do not claim parity or a speed advantage without paired trials.

## Investment and sequence

Allocate the first cycle roughly 35% to Mac interaction, 25% to grounding, 20% to interruption, 10% to evaluation and 10% to examples. Defer more personas, console skins, parallel desktop ports and vendor integrations. Advance by evidence, with the following indicative time boxes.

| Stage | Outcome | Exit demonstration |
| --- | --- | --- |
| v0.4 Guide · weeks 1–2 | Summon, explicitly select a window, ask by voice or text, hear one step and see a click-through marker. | Locate Export, wait 31 seconds, ask again, switch windows during inference and stop mid-speech. No stale pointer or input injection. |
| v0.5 Assist · weeks 3–4 | Inspect AX and DOM targets, confirm a single reversible action, observe the result. | Revalidate identity, role and bounds before execution. Abort on focus drift. User takeover freezes execution until explicit resume. |
| v0.6 Continuous · weeks 5–8 | Task state, correction, recovery and optional tools. | Change PDF to Word before saving. Keep completed steps, cancel pending work and verify the result. Trial a WorkDeck draft and an Aimake edit on sample content. |
| v1 candidate · weeks 9–12 | Signed, notarized Mac application, onboarding, provider diagnostics, updates, bilingual instructions and reproducible benchmark. | A new user completes a first task in under five minutes without maintainer help. Confirm real-device audio routes and permission denial recovery. |

For Assist, separate planned, dispatched, observed and verified actions in an ActionLedger. Never infer success from dispatch. Cancellation cannot undo completed side effects. Require a fresh explicit confirmation before sending, deleting, purchasing or publishing. Never delegate approval to content visible in a screenshot.

## Measurement and distribution

Build 100 tasks across system settings (15), web (20), editors (15), documents (15), Finder (10), interruption (15) and display/recovery (10). Record model, hardware, window geometry, language, audio route, network, failures and sample size. Score a hit inside an independently annotated control, count abstentions as misses on visible targets, and separately test absent targets. Compare products on the same task and machine. Keep captures out of public artifacts unless they are synthetic or project-owned.

Initial targets: summon under 200 ms, speech end to audible response P50 under 800 ms, stop to silence P95 under 200 ms, simple/complex pointer P50 under 800/2000 ms, at least 90% visible hits and zero stale outputs in the suite. Measure physical playback separately from first token, first packet and client acknowledgement.

Keep the runtime, guide and evaluation tools open. Use one short reproducible demo per release. Collect opt-in failure reports and repeat three publish/measure/improve cycles before expanding platforms. Evaluate hosted inference, private deployments and embedded software training only after observing repeat use. Track first successful task, repeat weekly use and cost per completed task. Keep raw speech, screen content and credentials out of telemetry.
