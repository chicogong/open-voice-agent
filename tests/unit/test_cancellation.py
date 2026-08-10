import asyncio

import pytest

from open_voice_agent.runtime.cancellation import CancellationScope


def test_scope_cancels_only_owned_tasks() -> None:
    async def scenario() -> None:
        owned = asyncio.create_task(asyncio.sleep(10))
        unrelated = asyncio.create_task(asyncio.sleep(0))
        scope = CancellationScope("round-1")
        scope.add(owned)

        report = await scope.cancel()
        await unrelated

        assert report.requested == 1
        assert report.completed == 1
        assert report.pending == 0
        assert owned.cancelled()
        assert unrelated.cancelled() is False
        assert scope.task_count == 0

    asyncio.run(scenario())


def test_scope_is_idempotent_and_closed_after_cancel() -> None:
    async def scenario() -> None:
        scope = CancellationScope("round-1")
        assert await scope.cancel() == await scope.cancel()

        task = asyncio.create_task(asyncio.sleep(0))
        with pytest.raises(RuntimeError, match="closed"):
            scope.add(task)
        await task

    asyncio.run(scenario())


def test_scope_validates_arguments() -> None:
    with pytest.raises(ValueError, match="round_id"):
        CancellationScope("")

    async def scenario() -> None:
        with pytest.raises(ValueError, match="timeout_s"):
            await CancellationScope("round-1").cancel(timeout_s=-1)

    asyncio.run(scenario())

