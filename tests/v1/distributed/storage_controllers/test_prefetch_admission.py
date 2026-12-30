# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for prefetch admission."""

# Standard
from contextlib import ExitStack
from unittest.mock import patch
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchPriority,
    PrefetchResult,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    InFlightPrefetchRequest,
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    RetainPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from tests.v1.distributed.utils import single_row_spec, wait_until


def wait_for_result(
    controller: PrefetchController, request_id: int, timeout: float = 5.0
) -> PrefetchResult | None:
    """Poll query_prefetch_result until it returns the request's result."""
    deadline = time.monotonic() + timeout
    while (result := controller.query_prefetch_result(request_id)) is None:
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.01)
    return result


def test_lookup_budget_reads_are_linear_in_a_burst() -> None:
    """A burst must account for outstanding lookups without quadratic reads."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=1 << 20, use_lazy=False, shm_name=""
        )
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        adapter = MockL2Adapter(adapter_config)
        stack.callback(adapter.close)
        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=RetainPrefetchPolicy(),
        )
        # Queue before start so all misses share a pass regardless of adapter timing.
        ids = []
        for i in range(8):
            key = ObjectKey(ObjectKey.IntHash2Bytes(i), "admission", 0, 0)
            ids.append(
                controller.submit_prefetch_request(single_row_spec([key], layout))
            )

        with patch.object(
            InFlightPrefetchRequest,
            "get_max_load_bytes",
            autospec=True,
            side_effect=InFlightPrefetchRequest.get_max_load_bytes,
        ) as reads:
            controller.start()
            stack.callback(controller.stop)
            for request_id in ids:
                result = wait_for_result(controller, request_id)
                assert result is not None
                assert result.l1_hit_count == result.l2_hit_count == 0
            assert 0 < reads.call_count <= len(ids)


@pytest.mark.parametrize(
    "priority, queue",
    [
        (PrefetchPriority.NORMAL, "pending_queue_size"),
        (PrefetchPriority.HIGH, "high_priority_queue_size"),
    ],
)
def test_abandoned_request_does_not_hold_up_the_queue(
    priority: PrefetchPriority, queue: str
) -> None:
    """A request abandoned while it waits for L1 room is never started, and a
    smaller one behind it that does fit gets its hit."""
    size_in_bytes = 1 << 20
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=size_in_bytes, use_lazy=False, shm_name=""
        )
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    object_bytes = 4096
    held, abandoned, live = (
        [
            ObjectKey(ObjectKey.IntHash2Bytes(i), "admission", 0, 0)
            for i in range(start, start + count)
        ]
        for start, count in ((0, 6), (10, 6), (20, 2))
    )
    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        manager.reserve_write(held + live, is_temporary=[False] * 8, layout_desc=layout)
        manager.finish_write(held + live)
        adapter = MockL2Adapter(adapter_config)
        stack.callback(adapter.close)
        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=RetainPrefetchPolicy(),
            # Room for 8 locked objects: held + live fit, held + abandoned do not.
            inflight_watermark=8.5 * object_bytes / size_in_bytes,
        )
        with patch.object(
            adapter,
            "submit_lookup_and_lock_task",
            side_effect=adapter.submit_lookup_and_lock_task,
        ) as lookups:
            controller.start()
            stack.callback(controller.stop)
            held_id = controller.submit_prefetch_request(single_row_spec(held, layout))
            held_result = wait_for_result(controller, held_id)
            assert held_result is not None and held_result.l1_hit_count == 6

            abandoned_id = controller.submit_prefetch_request(
                single_row_spec(abandoned, layout, priority=priority)
            )
            assert wait_until(lambda: controller.report_status()[queue] == 1)
            live_id = controller.submit_prefetch_request(single_row_spec(live, layout))
            assert controller.abandon_prefetch_request(abandoned_id) == {}

            live_result = wait_for_result(controller, live_id)
            assert live_result is not None and live_result.l1_hit_count == 2
            assert controller.report_status()[queue] == 0
            looked_up = {key for call in lookups.call_args_list for key in call.args[0]}
            assert looked_up.isdisjoint(abandoned)
