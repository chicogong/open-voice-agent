import asyncio
import os
import time

import pytest

from open_voice_agent.llm import OllamaStreamingLlm


@pytest.mark.llm_model
def test_local_ollama_model_streams_a_final_answer() -> None:
    url = os.getenv("OVA_OLLAMA_URL")
    if not url:
        pytest.skip("set OVA_OLLAMA_URL to execute the local LLM model test")

    async def scenario() -> None:
        provider = OllamaStreamingLlm(
            base_url=url,
            model=os.getenv("OVA_LLM_MODEL", "qwen3:4b-instruct"),
            max_tokens=80,
        )
        started = time.perf_counter()
        first_at = None
        chunks = []
        async for chunk in provider.stream("只回答两个字：你好"):
            if first_at is None:
                first_at = time.perf_counter()
            chunks.append(chunk)
        assert first_at is not None
        assert first_at - started < 5
        assert "你好" in "".join(chunks)
        assert provider.last_metrics is not None
        assert provider.last_metrics.completion_tokens > 0

    asyncio.run(scenario())
