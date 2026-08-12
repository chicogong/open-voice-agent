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
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
