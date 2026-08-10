import asyncio

from open_voice_agent.llm.coordinator import StreamingTurnCoordinator


class ControlledLlm:
    def __init__(self) -> None:
        self.cancelled = 0

    async def stream(self, transcript: str):
        try:
            yield f"{transcript}:first"
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


def test_new_turn_cancels_old_generation_without_stale_chunks() -> None:
    async def scenario() -> None:
        provider = ControlledLlm()
        emitted = []

        async def emit(message):
            emitted.append(message)

        coordinator = StreamingTurnCoordinator(provider, emit)
        first = await coordinator.start("one")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        second = await coordinator.start("two")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        interrupted = await coordinator.interrupt()

        assert first == 1
        assert second > first
        assert interrupted == second
        assert provider.cancelled == 2
        assert [item["text"] for item in emitted if item["delta"]] == ["one:first", "two:first"]
        assert coordinator.active_turn_id is None

    asyncio.run(scenario())


def test_provider_error_is_sent_as_llm_error() -> None:
    class BrokenLlm:
        async def stream(self, transcript):
            if transcript:
                raise RuntimeError("offline")
            yield "unreachable"

    async def scenario() -> None:
        emitted = []

        async def emit(message):
            emitted.append(message)

        coordinator = StreamingTurnCoordinator(BrokenLlm(), emit)
        await coordinator.start("hello")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert emitted[-1] == {"type": "error", "stage": "llm", "message": "offline"}

    asyncio.run(scenario())
