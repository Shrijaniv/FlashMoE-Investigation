"""Convert measured producer/final-consumer task completions into physical regions."""
from common import write_jsonl, write_json
from memory_analysis import analyze_memory


def convert_staging_trace(raw, layout, allocations, intermediate_size, hidden_size, element_bytes, rank, clock_id,
                          include_heap=False):
    if raw["overflow"]:
        raise ValueError("Profiling buffer overflow: retry with more --trace-capacity")
    producers, consumers = {}, {}
    for record in raw["records"]:
        kind = record["kind"]
        if kind not in (0, 1):
            continue
        if record["end_ns"] < record["begin_ns"]:
            raise ValueError("Task ends before it starts")
        columns = intermediate_size if kind == 0 else hidden_size
        if columns % record["tile_n"]:
            raise ValueError("Tile width does not divide feature width")
        ntiles = columns // record["tile_n"]
        row_tile, column_tile = divmod(record["tile"], ntiles)
        key = (record["base"], row_tile)
        target = producers if kind == 0 else consumers
        slot = target.setdefault(key, {})
        if column_tile in slot:
            raise ValueError("Duplicate producer/consumer task in traced step")
        slot[column_tile] = record
    if not producers or set(producers) != set(consumers):
        raise ValueError("Missing producer or consumer task group")
    events = []
    for key, tiles in producers.items():
        reads = consumers[key]
        sample = next(iter(tiles.values()))
        read_sample = next(iter(reads.values()))
        if set(tiles) != set(range(intermediate_size // sample["tile_n"])) or set(reads) != set(range(hidden_size // read_sample["tile_n"])):
            raise ValueError("Incomplete column tiles in producer/consumer group")
        last_read = max(r["end_ns"] for r in reads.values())
        first_read = min(r["begin_ns"] for r in reads.values())
        if first_read < max(r["end_ns"] for r in tiles.values()):
            raise ValueError("Consumer started before all producer tiles completed")
        for column, record in tiles.items():
            if not 0 < record["rows"] <= record["tile_m"]:
                raise ValueError("Invalid useful row count")
            for row in range(record["rows"]):
                offset = (record["base"] - layout["gemm0_staging_address"]
                          + ((key[1] * record["tile_m"] + row) * intermediate_size + column * record["tile_n"]) * element_bytes)
                region = f"base{key[0]}-tile{record['tile']}-row{row}"
                common = {"schema_version": 1, "rank": rank, "clock_id": clock_id, "step": 0,
                          "allocation_id": "gemm0_staging", "region_id": region, "generation": 0,
                          "offset": offset, "bytes": record["tile_n"] * element_bytes}
                events.extend([{**common, "event": "live", "ts_ns": record["end_ns"]},
                               {**common, "event": "dead", "ts_ns": last_read}])
    tracked = ["gemm0_staging"]
    if include_heap:
        heap_base = layout["sym_heap_address"]
        dispatch = {}
        for record in raw["records"]:
            if record["kind"] == 3:
                if record["base"] in dispatch:
                    raise ValueError("Duplicate dispatch production event")
                dispatch[record["base"]] = record

        def lifetime(offset, size, begin, end, role):
            if end < begin:
                raise ValueError("Heap consumer completed before its producer")
            region = f"{role}-offset{offset}"
            fields = {"schema_version": 1, "rank": rank, "clock_id": clock_id, "step": 0,
                      "allocation_id": "sym_heap", "region_id": region, "generation": 0,
                      "offset": offset, "bytes": size, "logical_role": role}
            events.extend([{**fields, "event": "live", "ts_ns": begin},
                           {**fields, "event": "dead", "ts_ns": end}])

        seen_input_rows = {base: set() for base in dispatch}
        for _, tiles in producers.items():
            sample = next(iter(tiles.values()))
            inbox = sample["input_base"]
            if inbox not in dispatch:
                raise ValueError("GEMM0 input has no local dispatch producer")
            d = dispatch[inbox]
            first_reader = min(r["begin_ns"] for r in tiles.values())
            last_reader = max(r["end_ns"] for r in tiles.values())
            if first_reader < d["end_ns"]:
                raise ValueError("GEMM0 started before dispatch production completed")
            row_tile = sample["tile"] // (intermediate_size // sample["tile_n"])
            for row in range(sample["rows"]):
                row_index = row_tile * sample["tile_m"] + row
                if row_index >= d["rows"] or row_index in seen_input_rows[inbox]:
                    raise ValueError("Dispatch useful-row coverage mismatch")
                seen_input_rows[inbox].add(row_index)
                lifetime(inbox - heap_base + row_index * hidden_size * element_bytes,
                         hidden_size * element_bytes, d["end_ns"], last_reader, "dispatch_inbox")
        if any(rows != set(range(dispatch[base]["rows"])) for base, rows in seen_input_rows.items()):
            raise ValueError("Dispatch rows have missing consumers")
        consumed = {}
        for record in raw["records"]:
            if record["kind"] == 2:
                for row in range(record["rows"]):
                    offset = (record["base"] - heap_base
                              + (row * hidden_size + record["tile"] * record["tile_n"]) * element_bytes)
                    key = (offset, record["tile_n"] * element_bytes)
                    if key in consumed:
                        raise ValueError("Duplicate combine consumer region")
                    consumed[key] = record
        for record in raw["records"]:
            if record["kind"] == 1:
                row_tile, col_tile = divmod(record["tile"], hidden_size // record["tile_n"])
                for row in range(record["rows"]):
                    offset = (record["output_base"] - heap_base
                              + ((row_tile * record["tile_m"] + row) * hidden_size
                                 + col_tile * record["tile_n"]) * element_bytes)
                    key = (offset, record["tile_n"] * element_bytes)
                    if key not in consumed:
                        raise ValueError("Expert output has no matching combine consumer")
                    reader = consumed.pop(key)
                    if reader["begin_ns"] < record["end_ns"]:
                        raise ValueError("Combine started before expert output completed")
                    lifetime(offset, key[1], record["end_ns"], reader["end_ns"], "expert_output")
        if consumed:
            raise ValueError("Combine region has no producer")
        tracked.append("sym_heap")
    events.sort(key=lambda e: (e["ts_ns"], e["event"] != "dead", e["allocation_id"], e["offset"]))
    for seq, event in enumerate(events):
        event["seq"] = seq
    metadata = {"schema_version": 1, "rank": rank, "clock_id": clock_id, "complete": True, "overflow": False,
                "tracked_allocation_ids": tracked,
                "steps": [{"step": 0, "start_ns": raw["start_ns"], "end_ns": raw["end_ns"]}],
                "semantics": "Useful rows: protocol/task producer completion to final consumer CTA completion; conservative reuse boundaries",
                "excluded": "Metadata, weights and IO are excluded; symmetric heap lifetime coverage is single-GPU only"}
    analyze_memory(allocations, events, metadata, rank)
    return events, metadata


def save_trace(run_directory, rank, events, metadata):
    write_jsonl(run_directory / f"events.rank{rank}.jsonl", events)
    write_json(run_directory / f"memory_trace.rank{rank}.json", metadata)
