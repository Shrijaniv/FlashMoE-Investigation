"""Reconstruct live physical byte regions from explicit producer/last-consumer events.

No GPU clock is compared with another GPU clock. Metadata supplies the measured
window, coverage and overflow status. Only tracked allocation scopes are analyzed.
"""
from bisect import bisect_left

def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def analyze_memory(allocations, events, metadata, rank):
    if metadata.get("schema_version") != 1 or metadata.get("rank") != rank:
        raise ValueError("Memory trace schema/rank mismatch")
    if metadata.get("complete") is not True or metadata.get("overflow") is not False:
        raise ValueError("Memory trace incomplete or overflow status not explicitly false")
    if not isinstance(metadata.get("clock_id"), str) or not metadata["clock_id"]:
        raise ValueError("Missing trace clock_id")
    tracked = metadata["tracked_allocation_ids"]
    lookup = {a["allocation_id"]: a for a in allocations}
    if not tracked or len(set(tracked)) != len(tracked) or any(a not in lookup for a in tracked):
        raise ValueError("Tracked allocations must be a nonempty unique subset of the allocation inventory")
    tracked_lookup = {a: lookup[a] for a in tracked}
    allocated = sum(integer(a["bytes"], "allocation bytes") for a in tracked_lookup.values())
    windows = metadata["steps"]
    if not windows:
        raise ValueError("At least one step window is required")
    steps = {}
    for window in windows:
        step = integer(window["step"], "step")
        if step in steps:
            raise ValueError("Duplicate step window")
        begin, end = integer(window["start_ns"], "start_ns"), integer(window["end_ns"], "end_ns")
        if end <= begin:
            raise ValueError("Step duration must be positive")
        steps[step] = (begin, end)
    separated = {step: [] for step in steps}
    for event in events:
        if event.get("schema_version") != 1 or event.get("rank") != rank or event.get("clock_id") != metadata["clock_id"]:
            raise ValueError("Event schema/rank/clock mismatch")
        if event["step"] not in separated:
            raise ValueError("Event references unknown step")
        if event["allocation_id"] not in tracked_lookup:
            raise ValueError("Event references untracked allocation")
        ts = integer(event["ts_ns"], "ts_ns")
        begin, end = steps[event["step"]]
        if not begin <= ts <= end:
            raise ValueError("Event outside step window")
        if event["event"] not in ("live", "dead"):
            raise ValueError("Expected live/dead memory event")
        integer(event["offset"], "offset")
        integer(event["bytes"], "bytes", 1)
        integer(event["generation"], "generation")
        if event["offset"] + event["bytes"] > tracked_lookup[event["allocation_id"]]["bytes"]:
            raise ValueError("Memory event exceeds allocation capacity")
        if not isinstance(event["region_id"], str) or not event["region_id"]:
            raise ValueError("region_id must be a nonempty string")
        separated[event["step"]].append(event)

    classes = sorted({a["buffer_class"] for a in tracked_lookup.values()})
    results, timelines = [], []
    for step, (begin, end) in steps.items():
        current, area, peak, max_gap = 0, 0, 0, 0
        last_ts = begin
        active, seen = {}, set()
        ranges = {allocation: [] for allocation in tracked}
        range_ends = {}
        class_live = {name: 0 for name in classes}
        class_area = {name: 0 for name in classes}
        lifetimes = {name: [] for name in classes}
        rows = separated[step]
        # Preserve producer-defined order at identical timestamps. Events require seq.
        for event in rows:
            integer(event["seq"], "seq")
        if len({e["seq"] for e in rows}) != len(rows):
            raise ValueError("Duplicate event sequence number within a step")
        rows = sorted(rows, key=lambda e: (e["ts_ns"], e["seq"]))
        timeline = [{"rank": rank, "step": step, "ts_ns": begin, "live_bytes": 0,
                     "allocated_bytes": allocated, "by_class": dict(class_live)}]
        for event in rows:
            ts = event["ts_ns"]
            if ts > last_ts:
                peak = max(peak, current)
                max_gap = max(max_gap, allocated - current)
            area += current * (ts - last_ts)
            for name in classes:
                class_area[name] += class_live[name] * (ts - last_ts)
            last_ts = ts
            key = (event["allocation_id"], event["region_id"], event["generation"])
            cls = tracked_lookup[event["allocation_id"]]["buffer_class"]
            size, offset = event["bytes"], event["offset"]
            if event["event"] == "live":
                if key in seen:
                    raise ValueError("Duplicate live event or reused generation")
                offsets = ranges[key[0]]
                index = bisect_left(offsets, offset)
                if ((index and range_ends[(key[0], offsets[index - 1])] > offset)
                        or (index < len(offsets) and offsets[index] < offset + size)):
                    raise ValueError("Overlapping live regions would double-count physical storage")
                offsets.insert(index, offset)
                range_ends[(key[0], offset)] = offset + size
                seen.add(key)
                active[key] = event
                current += size
                class_live[cls] += size
            else:
                if key not in active:
                    raise ValueError("Dead event without matching live event")
                birth = active.pop(key)
                if (birth["bytes"], birth["offset"]) != (size, offset):
                    raise ValueError("Live/dead region extent mismatch")
                offsets = ranges[key[0]]
                offsets.pop(bisect_left(offsets, offset))
                del range_ends[(key[0], offset)]
                current -= size
                class_live[cls] -= size
                lifetimes[cls].append(ts - birth["ts_ns"])
            if not 0 <= current <= allocated:
                raise ValueError("Live bytes outside allocation capacity")
            point = {"rank": rank, "step": step, "ts_ns": ts, "live_bytes": current,
                     "allocated_bytes": allocated, "by_class": dict(class_live)}
            if timeline[-1]["ts_ns"] == ts:
                timeline[-1] = point
            else:
                timeline.append(point)
        if active:
            raise ValueError("Unclosed live regions at end of step; cross-step lifetimes need a continuous window")
        if end > last_ts:
            peak = max(peak, current)
            max_gap = max(max_gap, allocated - current)
        area += current * (end - last_ts)
        timeline.append({"rank": rank, "step": step, "ts_ns": end, "live_bytes": current,
                         "allocated_bytes": allocated, "by_class": dict(class_live)})
        duration = end - begin
        result = {
            "rank": rank, "step": step, "duration_ns": duration,
            "tracked_allocated_bytes": allocated, "peak_live_bytes": peak,
            "average_live_bytes": area / duration,
            "average_utilization": area / (allocated * duration) if allocated else None,
            "max_gap_bytes": max_gap, "average_gap_bytes": allocated - area / duration,
            "gap_byte_ns": allocated * duration - area, "tracked_allocation_ids": tracked,
            "coverage": "all_inventory" if set(tracked) == set(lookup) else "tracked_subset",
            "clock_id": metadata["clock_id"],
            "semantics": metadata.get("semantics", "explicit producer/final-consumer events"),
            "by_class": {name: {
                "allocated_bytes": sum(a["bytes"] for a in tracked_lookup.values() if a["buffer_class"] == name),
                "average_live_bytes": class_area[name] / duration,
                "region_lifetimes_ns": lifetimes[name],
            } for name in classes},
        }
        results.append(result)
        timelines.extend(timeline)
    return results, timelines
