import subprocess
import sys


def test_custom_llm_example_uses_the_installed_public_surface() -> None:
    result = subprocess.run(
        [sys.executable, "examples/custom_llm.py"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "You said: hello\n"
