# SPDX-License-Identifier: Apache-2.0
"""Tests for the lookups of an engine whose workers are no longer registered:
the reaper scan suspends them, and they start again when the engine asks."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    MemoryLayoutDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager
from tests.v1.distributed.utils import wait_until

MODEL = "m"
CHUNK_SIZE = 256
CHUNK_BYTES = 65536
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([CHUNK_BYTES])], dtypes=[torch.uint8])
L1_CHUNKS = 40
# The prompts of engines A and B, in chunks. L1 may hold 8 chunks for lookups:
# one prompt of A and the one of B do not fit together, nor do two of A.
A_CHUNKS, B_CHUNKS = 6, 3


def _tokens(prompt: int, num_chunks: int) -> tuple[int, ...]:
    return tuple(prompt * 10_000 + i for i in range(num_chunks * CHUNK_SIZE))


class _Server:
    """A lookup module over a real storage manager with a mock L2, and two
    registered engines, ``a`` and ``b``."""

    def __init__(self, storage_manager: StorageManager) -> None:
        self.storage_manager = storage_manager
        self.hasher = TokenHasher(chunk_size=CHUNK_SIZE)
        ctx = mock.Mock()
        ctx.default_chunk_size = CHUNK_SIZE
        ctx.default_token_hasher = self.hasher
        ctx.storage_manager = storage_manager
        ctx.session_manager = SessionManager(self.hasher, cleanup_interval=None)
        ctx.get_read_owners.side_effect = lambda request_id: (
            ctx.session_manager.get(request_id).get_prefetch_owners()
        )
        ctx.event_bus.has_subscribers.return_value = False
        self.registry = ctx.layout_desc_registry = LayoutDescRegistry()
        self.register("a")
        self.register("b")
        self.module = LookupModule(ctx)

    def register(self, engine_id: str) -> None:
        self.registry.register(
            MODEL,
            1,
            LAYOUT,
            CHUNK_SIZE,
            self.hasher.hash_algorithm_name,
            engine_id=engine_id,
        )

    def unregister(self, engine_id: str) -> None:
        self.registry.unregister(MODEL, 1, engine_id)

    def scan(self) -> None:
        """One reaper scan, as the management module runs it."""
        assert self.module.reap_stale_instances(120.0, 3600.0) == []

    def key(self, request_id: str, prompt: int, num_chunks: int) -> IPCCacheServerKey:
        num_tokens = num_chunks * CHUNK_SIZE
        return IPCCacheServerKey.from_token_ids(
            model_name=MODEL,
            world_size=1,
            worker_id=None,
            token_ids=_tokens(prompt, num_chunks),
            start=0,
            end=num_tokens,
            request_id=request_id,
        )

    def store(self, prompt: int, num_chunks: int) -> None:
        """Make the prompt's chunks resident and unlocked in L1."""
        hashes = [
            TokenHasher.hash_to_bytes(h)
            for h in self.hasher.compute_chunk_hashes(list(_tokens(prompt, num_chunks)))
        ]
        obj_keys = ipc_key_to_object_keys(
            self.key("store", prompt, num_chunks),
            hashes,
            [0],
            DEFAULT_SHARD_REPLICATION_DESC,
        )[0]
        reserved, owners = self.storage_manager.reserve_write(obj_keys, LAYOUT)
        assert len(reserved) == num_chunks
        self.storage_manager.finish_write(obj_keys, owners)

    def hit_tokens(self, request_id: str) -> int | None:
        return self.module.query_prefetch_status(request_id).restorable_hit_tokens

    def hit_within(self, request_id: str, timeout: float) -> int | None:
        """Poll the lookup as an engine does; None if it is still pending."""
        hits: list[int] = []

        def answered() -> bool:
            hit = self.hit_tokens(request_id)
            if hit is not None:
                hits.append(hit)
            return bool(hits)

        return hits[0] if wait_until(answered, timeout) else None

    def num_queued(self) -> int:
        return self._controller_status()["pending_queue_size"]

    def num_finished(self) -> int:
        """Finished lookups whose result nobody has asked for yet."""
        return self._controller_status()["completed_results_count"]

    def _controller_status(self) -> dict[str, int]:
        return self.storage_manager.report_status()["prefetch_controller"]


@pytest.fixture
def server() -> Iterator[_Server]:
    storage_manager = StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=L1_CHUNKS * CHUNK_BYTES, use_lazy=False
                )
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[MockL2AdapterConfig(max_size_gb=0.1, mock_bandwidth_gb=10.0)]
            ),
            prefetch_inflight_watermark=8.5 / L1_CHUNKS,
        )
    )
    yield _Server(storage_manager)
    storage_manager.close()


def _queue_a_lookup_behind_an_answered_one(
    server: _Server, engine_id: str | None = "a"
) -> IPCCacheServerKey:
    """Leave engine A with one answered lookup, whose read locks fill the
    budget, and a second one, ``a-queued``, waiting behind it.

    Returns:
        The key of the answered lookup.
    """
    answered, queued = (
        server.key("a-answered", 1, A_CHUNKS),
        server.key("a-queued", 2, A_CHUNKS),
    )
    server.store(1, A_CHUNKS)
    server.store(2, A_CHUNKS)
    server.module.lookup(answered, 1, engine_id=engine_id)
    assert server.hit_within("a-answered", 5) == A_CHUNKS * CHUNK_SIZE
    server.module.lookup(queued, 1, engine_id=engine_id)
    assert wait_until(lambda: server.num_queued() == 1)
    return answered


def test_healthy_engine_gets_its_hit_once_the_dead_ones_locks_are_gone(
    server: _Server,
) -> None:
    """The dead engine's queued lookup takes no new locks ahead of B's."""
    answered = _queue_a_lookup_behind_an_answered_one(server)
    b_key = server.key("b", 3, B_CHUNKS)
    server.store(3, B_CHUNKS)
    server.module.lookup(b_key, 1, engine_id="b")

    server.unregister("a")
    server.scan()
    # Stands for the read-lock TTL, which is what frees them in production.
    server.module.free_lookup_locks(answered, 1)

    assert server.hit_within("b", 5) == B_CHUNKS * CHUNK_SIZE


def test_returning_engine_gets_its_hit(server: _Server) -> None:
    """A suspended lookup starts again when its engine polls, also after
    several scans, and is then not suspended while the engine is registered."""
    answered = _queue_a_lookup_behind_an_answered_one(server)
    server.unregister("a")
    server.scan()
    assert wait_until(lambda: server.num_queued() == 0)
    server.scan()

    server.register("a")
    assert server.hit_tokens("a-queued") is None
    assert wait_until(lambda: server.num_queued() == 1)
    server.scan()
    server.module.free_lookup_locks(answered, 1)

    assert server.hit_within("a-queued", 5) == A_CHUNKS * CHUNK_SIZE


def test_finished_lookup_is_kept(server: _Server) -> None:
    """An engine may unregister only for a while (sleep mode): a result that
    was ready before is still there, with its read locks, at the next poll."""
    server.store(1, A_CHUNKS)
    server.module.lookup(server.key("a", 1, A_CHUNKS), 1, engine_id="a")
    assert wait_until(lambda: server.num_finished() == 1)

    server.unregister("a")
    server.scan()
    server.register("a")

    assert server.hit_tokens("a") == A_CHUNKS * CHUNK_SIZE


@pytest.mark.parametrize("engine_id", ["a", None], ids=["registered", "no_engine_id"])
def test_lookup_of_a_silent_engine_is_kept(
    server: _Server, engine_id: str | None
) -> None:
    """An engine may stop polling while its scheduler is busy, and one that
    sent no ``engine_id`` cannot be told from others: both keep their place."""
    if engine_id is None:
        server.registry.unregister(MODEL, 1, "b")
    answered = _queue_a_lookup_behind_an_answered_one(server, engine_id)
    if engine_id is None:
        server.unregister("a")

    server.scan()
    b_key = server.key("b", 3, B_CHUNKS)
    server.register("b")
    server.store(3, B_CHUNKS)
    server.module.lookup(b_key, 1, engine_id="b")
    assert wait_until(lambda: server.num_queued() == 2)
    server.module.free_lookup_locks(answered, 1)

    # A's lookup starts first although nobody polls it, and holds B's back.
    assert wait_until(lambda: server.num_queued() == 1)
    assert server.hit_tokens("b") is None
    assert server.hit_within("a-queued", 5) == A_CHUNKS * CHUNK_SIZE


def test_waiting_client_is_answered(server: _Server) -> None:
    """A client blocked in ``wait_prefetch_status`` does not poll, so its
    lookup keeps running while its engine is not registered."""
    answered = _queue_a_lookup_behind_an_answered_one(server)
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(server.module.wait_prefetch_status, "a-queued", 5.0)
        assert not wait_until(waiting.done, 0.2)
        server.unregister("a")
        server.scan()
        server.module.free_lookup_locks(answered, 1)
        assert waiting.result(timeout=10) == A_CHUNKS * CHUNK_SIZE


def test_lookup_can_be_suspended_after_a_wait_ended(server: _Server) -> None:
    """A wait that timed out no longer keeps the lookup."""
    _queue_a_lookup_behind_an_answered_one(server)
    assert server.module.wait_prefetch_status("a-queued", 0.05) is None
    server.unregister("a")
    server.scan()
    assert wait_until(lambda: server.num_queued() == 0)
