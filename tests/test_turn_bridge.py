"""Unit and optional live integration tests for the causal turn-taking bridge."""

from __future__ import annotations

import unittest

from open_voice_agent.runtime.turn_bridge import (
    LocalRuleTurnConfig,
    LocalRuleTurnEngine,
    TurnAction,
    TurnDecisionEngine,
    TurnPilotBridgeAdapter,
)


class LocalRuleTurnEngineTests(unittest.TestCase):
    def test_implements_protocol(self) -> None:
        engine = LocalRuleTurnEngine()
        self.assertIsInstance(engine, TurnDecisionEngine)

    def test_waits_during_speech_and_commits_after_pause(self) -> None:
        engine = LocalRuleTurnEngine(LocalRuleTurnConfig(min_pause_commit_ms=500))
        engine.begin_turn("s1", "r1", now_ms=0)
        engine.on_vad(100, speech_active=True)
        engine.on_transcript(300, "帮我查一下今天的天气", is_final=False)
        self.assertEqual(engine.evaluate(350).action, TurnAction.WAIT)

        engine.on_vad(600, speech_active=False)
        self.assertEqual(engine.evaluate(900).action, TurnAction.WAIT)

        directive = engine.evaluate(1150)
        self.assertEqual(directive.action, TurnAction.COMMIT)
        self.assertEqual(directive.reason, "acoustic_pause_threshold")

    def test_semantic_completion_accelerates_commit(self) -> None:
        engine = LocalRuleTurnEngine(
            LocalRuleTurnConfig(min_pause_commit_ms=600, semantic_fast_pause_ms=220)
        )
        engine.begin_turn("s1", "r2", now_ms=0)
        engine.on_vad(100, speech_active=True)
        engine.on_transcript(400, "明天北京天气怎么样？", is_final=True)
        engine.on_vad(450, speech_active=False)
        engine.on_semantic(520, complete_probability=0.92)
        directive = engine.evaluate(700)
        self.assertEqual(directive.action, TurnAction.COMMIT)
        self.assertEqual(directive.reason, "semantic_turn_complete")

    def test_false_interruption_grace_and_true_barge_in(self) -> None:
        engine = LocalRuleTurnEngine(LocalRuleTurnConfig(barge_in_grace_ms=220))
        engine.begin_turn("s1", "r3", now_ms=0)
        engine.on_assistant_state(0, speaking=True)
        engine.on_vad(100, speech_active=True)
        # Within grace window -> wait (prevents false interruption on cough/noise)
        self.assertEqual(engine.evaluate(250).action, TurnAction.WAIT)
        # Sustained speech past grace window -> interrupt
        directive = engine.evaluate(360)
        self.assertEqual(directive.action, TurnAction.INTERRUPT)
        self.assertEqual(directive.reason, "sustained_user_barge_in")

    def test_backchannel_and_echo_are_suppressed_during_playback(self) -> None:
        engine = LocalRuleTurnEngine()
        engine.begin_turn("s1", "r4", now_ms=0)
        engine.on_assistant_state(0, speaking=True)
        engine.on_vad(100, speech_active=True, echo_likely=True)
        self.assertEqual(engine.evaluate(200).action, TurnAction.IGNORE)

        engine.on_vad(300, speech_active=True, echo_likely=False)
        engine.on_transcript(350, "嗯嗯", is_final=True)
        self.assertEqual(engine.evaluate(380).action, TurnAction.BACKCHANNEL)

    def test_input_backlogged_forces_wait(self) -> None:
        engine = LocalRuleTurnEngine()
        engine.begin_turn("s1", "r5", now_ms=0)
        engine.on_vad(100, speech_active=True)
        engine.on_transcript(300, "你好", is_final=True)
        engine.on_vad(400, speech_active=False)
        directive = engine.evaluate(1200, input_backlogged=True)
        self.assertEqual(directive.action, TurnAction.WAIT)
        self.assertEqual(directive.reason, "input_backlogged")


class TurnPilotBridgeAdapterTests(unittest.TestCase):
    @unittest.skipUnless(
        TurnPilotBridgeAdapter.is_available(),
        "turnpilot is not on PYTHONPATH",
    )
    def test_live_turnpilot_bridge_commit_and_backlog(self) -> None:
        adapter = TurnPilotBridgeAdapter()
        self.assertIsInstance(adapter, TurnDecisionEngine)
        adapter.begin_turn("s-tp", "r-tp-1", now_ms=0)
        adapter.on_vad(100, speech_active=True)
        adapter.on_transcript(400, "Please summarize the voice latency metrics.", is_final=True)
        adapter.on_vad(500, speech_active=False)
        adapter.on_semantic(600, complete_probability=0.95)

        backlogged = adapter.evaluate(1200, input_backlogged=True)
        self.assertEqual(backlogged.action, TurnAction.WAIT)
        self.assertEqual(backlogged.engine, "turnpilot")

        decision = adapter.evaluate(1200, input_backlogged=False)
        self.assertTrue(decision.is_current)
        self.assertEqual(decision.engine, "turnpilot")
        self.assertIn(decision.action, (TurnAction.COMMIT, TurnAction.WAIT))


if __name__ == "__main__":
    unittest.main()
