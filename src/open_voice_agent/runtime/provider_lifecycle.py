"""Deterministic validation, warmup, and close ordering for providers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum

from open_voice_agent.runtime.providers import (
    AsyncCloseableProvider,
    ProviderCapabilities,
    ProviderMetadata,
    ProviderStage,
    WarmableProvider,
)


class ProviderLifecycleState(str, Enum):
    CREATED = "created"
    READY = "ready"
    CLOSED = "closed"


class ProviderContractError(TypeError):
    """Raised when configured behavior disagrees with provider metadata."""


@dataclass(frozen=True, slots=True)
class ProviderCloseFailure:
    stage: ProviderStage
    error: str


class ProviderCloseError(RuntimeError):
    """Raised after every owned provider received its close opportunity."""

    def __init__(self, failures: tuple[ProviderCloseFailure, ...]) -> None:
        self.failures = failures
        detail = "; ".join(f"{failure.stage.value}: {failure.error}" for failure in failures)
        super().__init__(f"provider close failed: {detail}")


@dataclass(frozen=True, slots=True)
class ProviderBinding:
    stage: ProviderStage
    provider: object
    owned: bool = False


class ProviderLifecycleManager:
    """Own provider readiness and deterministic reverse-order shutdown."""

    def __init__(self, bindings: tuple[ProviderBinding, ...]) -> None:
        stages = tuple(binding.stage for binding in bindings)
        if len(set(stages)) != len(stages):
            raise ProviderContractError("provider stages must not be duplicated")
        for binding in bindings:
            self._validate_binding(binding)
        self._bindings = bindings
        self._operation_lock = asyncio.Lock()
        self._warmed: set[ProviderStage] = set()
        self._state = (
            ProviderLifecycleState.CREATED
            if any(self._capabilities(binding).warmup for binding in bindings)
            else ProviderLifecycleState.READY
        )

    @property
    def state(self) -> ProviderLifecycleState:
        return self._state

    @property
    def is_ready(self) -> bool:
        return self._state is ProviderLifecycleState.READY

    def require_ready(self) -> None:
        if self._state is ProviderLifecycleState.CLOSED:
            raise RuntimeError("provider lifecycle is closed")
        if self._state is not ProviderLifecycleState.READY:
            raise RuntimeError("provider lifecycle requires warmup")

    async def warmup(self) -> None:
        async with self._operation_lock:
            if self._state is ProviderLifecycleState.CLOSED:
                raise RuntimeError("provider lifecycle is closed")
            if self._state is ProviderLifecycleState.READY:
                return
            for binding in self._bindings:
                capabilities = self._capabilities(binding)
                if not capabilities.warmup or binding.stage in self._warmed:
                    continue
                provider = binding.provider
                if not isinstance(provider, WarmableProvider):
                    raise ProviderContractError(
                        f"{binding.stage.value} declares warmup without warmup()"
                    )
                await provider.warmup()
                self._warmed.add(binding.stage)
            self._state = ProviderLifecycleState.READY

    async def aclose(self) -> None:
        async with self._operation_lock:
            if self._state is ProviderLifecycleState.CLOSED:
                return
            self._state = ProviderLifecycleState.CLOSED
            failures: list[ProviderCloseFailure] = []
            closed_ids: set[int] = set()
            for binding in reversed(self._bindings):
                provider = binding.provider
                provider_id = id(provider)
                capabilities = self._capabilities(binding)
                if not binding.owned or not capabilities.async_close or provider_id in closed_ids:
                    continue
                closed_ids.add(provider_id)
                if not isinstance(provider, AsyncCloseableProvider):
                    failures.append(
                        ProviderCloseFailure(
                            binding.stage, f"{type(provider).__name__} has no aclose()"
                        )
                    )
                    continue
                try:
                    await provider.aclose()
                except Exception as error:
                    failures.append(ProviderCloseFailure(binding.stage, str(error)))
            if failures:
                raise ProviderCloseError(tuple(failures))

    @staticmethod
    def _validate_binding(binding: ProviderBinding) -> None:
        provider = binding.provider
        if not isinstance(provider, ProviderMetadata):
            raise ProviderContractError(f"{binding.stage.value} provider has no capabilities")
        capabilities = provider.capabilities
        if capabilities.stage is not binding.stage:
            raise ProviderContractError(
                f"configured {binding.stage.value} provider declares stage {capabilities.stage.value}"
            )
        if capabilities.warmup and not isinstance(provider, WarmableProvider):
            raise ProviderContractError(f"{binding.stage.value} declares warmup without warmup()")
        if capabilities.async_close and not isinstance(provider, AsyncCloseableProvider):
            raise ProviderContractError(f"{binding.stage.value} declares async_close without aclose()")

    @staticmethod
    def _capabilities(binding: ProviderBinding) -> ProviderCapabilities:
        provider = binding.provider
        if not isinstance(provider, ProviderMetadata):  # pragma: no cover - constructor enforces this
            raise ProviderContractError(f"{binding.stage.value} provider has no capabilities")
        return provider.capabilities
