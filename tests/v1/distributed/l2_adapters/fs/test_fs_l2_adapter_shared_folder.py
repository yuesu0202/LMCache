# SPDX-License-Identifier: Apache-2.0
"""Two FSL2Adapters on one folder, as when several servers share a mount,
store the same keys at the same time."""

# Standard
from pathlib import Path
from typing import cast
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj

_SIZE = 64 * 1024
_KEYS = [
    ObjectKey(chunk_hash=bytes([i] * 4), model_name="llama", kv_rank=0)
    for i in range(32)
]


class _Buf:
    """MemoryObj stand-in. With a barrier, both adapters have found the key
    missing before either of them starts to write it."""

    def __init__(self, data: bytes, barrier: threading.Barrier | None = None) -> None:
        self._data = bytearray(data)
        self._barrier = barrier

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        if self._barrier is not None:
            self._barrier.wait(timeout=10)
        return memoryview(self._data)


def _store_together(adapters: list[FSL2Adapter], payloads: list[bytes]) -> list[bool]:
    """Store ``_KEYS`` through every adapter at once; return each success."""
    barriers = [threading.Barrier(len(adapters)) for _ in _KEYS]
    tasks = []
    for adp, payload in zip(adapters, payloads, strict=True):
        bufs = cast("list[MemoryObj]", [_Buf(payload, b) for b in barriers])
        tasks.append((adp, adp.submit_store_task(_KEYS, bufs)))
    results = []
    deadline = time.monotonic() + 30.0
    for adp, task_id in tasks:
        while (done := adp.pop_completed_store_tasks().get(task_id)) is None:
            assert time.monotonic() < deadline, "store did not complete in time"
            time.sleep(0.005)
        results.append(done.is_successful())
    return results


def _load(adp: FSL2Adapter) -> list[bytes | None]:
    """Load ``_KEYS``; return each key's bytes, or None on a miss."""
    bufs = [_Buf(bytes(_SIZE)) for _ in _KEYS]
    task_id = adp.submit_load_task(_KEYS, cast("list[MemoryObj]", bufs))
    deadline = time.monotonic() + 30.0
    while (bitmap := adp.query_load_result(task_id)) is None:
        assert time.monotonic() < deadline, "load did not complete in time"
        time.sleep(0.005)
    return [bytes(b.byte_array) if bitmap.test(i) else None for i, b in enumerate(bufs)]


@pytest.mark.parametrize("checksum", ["none", "crc32"])
@pytest.mark.parametrize("relative_tmp_dir", [None, "staging"])
def test_overlapping_stores_leave_whole_objects(
    tmp_path: Path, relative_tmp_dir: str | None, checksum: str
) -> None:
    """Both adapters succeed, each key holds the object of one of them, and no
    staging file is left."""
    adapters = [
        FSL2Adapter(
            FSL2AdapterConfig(
                base_path=str(tmp_path),
                relative_tmp_dir=relative_tmp_dir,
                checksum=checksum,
            )
        )
        for _ in range(2)
    ]
    payloads = [b"a" * _SIZE, b"b" * _SIZE]
    try:
        stored = _store_together(adapters, payloads)
        for adp in adapters:
            assert set(_load(adp)) <= set(payloads)
        assert stored == [True, True]
    finally:
        for adp in adapters:
            adp.close()
    files = {p.name for p in tmp_path.rglob("*") if p.is_file()}
    assert files == {encode_fs_filename(key) for key in _KEYS}
