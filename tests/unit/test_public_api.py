import subprocess
import sys


def test_base_package_import_does_not_load_optional_numeric_dependencies() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import open_voice_agent; "
                "assert 'numpy' not in sys.modules; "
                "assert open_voice_agent.AgentSessionReplay.__name__ == 'AgentSessionReplay'; "
                "assert open_voice_agent.AgentSessionConfig('public').turn_policy "
                "== open_voice_agent.TurnPolicy(); "
                "assert open_voice_agent.AgentProviders().llm is None"
                "; assert open_voice_agent.SessionLifecycleEvent.__name__ "
                "== 'SessionLifecycleEvent'"
                "; assert open_voice_agent.TurnLatencyEvent.__name__ "
                "== 'TurnLatencyEvent'"
                "; assert open_voice_agent.SessionEventSinkFailure.__name__ "
                "== 'SessionEventSinkFailure'"
                "; assert not open_voice_agent.SessionEventPrivacy().include_played_text"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
