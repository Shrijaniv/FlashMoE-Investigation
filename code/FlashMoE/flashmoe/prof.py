"""Host side of the in-kernel timelines (csrc/include/flashmoe/infra/prof.cuh).

Set FLASHMOE_PROFILE=1 before flashmoe.initialize to build the recording kernel. The event
buffer follows sm-profiler's layout; the tags are a parallel array with the same indexing.
"""
import os
from pathlib import Path

import numpy as np

MAX_EVENT_TYPES = 32  # SM_PROFILER_MAX_EVENT_TYPES
EVENT_DTYPE = np.dtype([("event_id", "<u4"), ("event_no", "<u4"), ("block_id", "<u4"), ("group_idx", "<u4"),
                        ("sm_id", "<u4"), ("type", "<u4"), ("start_ns", "<u8"), ("end_ns", "<u8")])
assert EVENT_DTYPE.itemsize == 40  # sizeof(SmProfilerDeviceEvent)

# keep in sync with prof::Event in prof.cuh
BLOCK, DISPATCH, GEMM0, GEMM1, COMBINE, INBOX_ARRIVE, COMBINE_ARRIVE, COMBINE_ARRIVE_ROW = range(8)


def enabled() -> bool:
    return os.environ.get("FLASHMOE_PROFILE") == "1"


def source_prelude() -> str:
    default = Path(__file__).resolve().parents[2] / "sm-profiler" / "cuda" / "sm_profiler.h"
    header = Path(os.environ.get("SM_PROFILER_HEADER", default))
    if not header.exists():
        raise FileNotFoundError(f"sm_profiler.h not found at {header}; set SM_PROFILER_HEADER")
    return f'#define FLASHMOE_PROFILE 1\n#include "{header}"\n'


def layout(blocks: int, groups: int, max_events: int) -> tuple:
    """Byte offsets of counters and events, and the total size. Mirrors __sm_profiler_parse_buffer."""
    def round8(n):
        return (n + 7) // 8 * 8
    counters = 16
    active = counters + round8(blocks * groups * 4)
    events = active + round8(blocks * groups * MAX_EVENT_TYPES * 4)
    return counters, events, events + blocks * groups * max_events * EVENT_DTYPE.itemsize


def parse(raw: bytes, tags_raw: bytes, blocks: int, groups: int, max_events: int) -> dict:
    """Turn the two device buffers into flat arrays of recorded events."""
    counters_at, events_at, total = layout(blocks, groups, max_events)
    assert len(raw) == total, (len(raw), total)
    n = blocks * groups
    counts = np.frombuffer(raw, "<u4", n, counters_at).astype(np.int64)
    events = np.frombuffer(raw, EVENT_DTYPE, n * max_events, events_at).reshape(n, max_events)
    tags = np.frombuffer(tags_raw, "<u4", n * max_events * 4).reshape(n, max_events, 4)
    keep = np.arange(max_events)[None, :] < np.minimum(counts, max_events)[:, None]
    return {"events": events[keep], "tags": tags[keep], "lost": int(np.maximum(counts - max_events, 0).sum())}


class Profiler:
    """Records one forward pass: arm(), run it, then read()."""

    def __init__(self, handle, device, max_events: int = 2048):
        import torch
        self.mod = handle.mod
        self.blocks, self.threads, self.bM, self.bN0, self.bN1 = self.mod.prof_launch_info(handle.context)
        self.groups = self.threads // 32
        self.max_events = max_events
        total = layout(self.blocks, self.groups, max_events)[2]
        self.buffer = torch.zeros(total, dtype=torch.uint8, device=device)
        self.tags = torch.zeros(self.blocks * self.groups * max_events * 16, dtype=torch.uint8, device=device)

    def arm(self) -> None:
        import torch
        self.buffer.zero_()
        self.tags.zero_()
        header = np.array([(self.blocks << 32) | self.groups, (self.max_events << 32) | 1], dtype="<u8")
        self.buffer[:16].copy_(torch.from_numpy(header.view(np.uint8)))
        torch.cuda.synchronize()
        self.mod.prof_set(self.buffer.data_ptr(), self.tags.data_ptr())

    def read(self) -> dict:
        import torch
        torch.cuda.synchronize()
        self.mod.prof_set(0, 0)
        return parse(self.buffer.cpu().numpy().tobytes(), self.tags.cpu().numpy().tobytes(),
                     self.blocks, self.groups, self.max_events)
