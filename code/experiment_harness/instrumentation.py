"""Generate an isolated header overlay with task-boundary tracing hooks."""
from pathlib import Path
import shutil


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("FlashMoE instrumentation anchor changed; refusing an ambiguous source rewrite")
    return text.replace(old, new, 1)


def prepare_overlay(root, destination):
    root, destination = Path(root), Path(destination)
    # Called only by the cache-lock owner, before compilation of a new artifact.
    shutil.copytree(root / "csrc/include", destination, dirs_exist_ok=True)
    trace_header = Path(__file__).parent / "native/team12_trace.cuh"
    shutil.copy2(trace_header, destination / trace_header.name)
    processor_path = destination / "flashmoe/processor.cuh"
    text = processor_path.read_text()
    text = replace_once(text, '#include "combine.cuh"', '#include "team12_trace.cuh"\n#include "combine.cuh"')
    for kind, type_name, tiler, base, stride in (
        (0, "GEMM0", "TileGEMM0", "task.cData[0]", "I"),
        (1, "GEMM1", "TileGEMM1", "task.aData", "I"),
        (2, "combine", "TileGEMM1", "tokens", "H"),
    ):
        opening = f"case TaskType::{type_name}: {{"
        text = replace_once(text, opening, opening + f"\n          const auto harness_begin = harness_task_begin({kind});")
        if kind == 0:
            anchor = """          __syncthreads();
          if (!threadIdx.x) {
            cuda::atomic_ref<uint, cuda::thread_scope_device> tileSync{*(pA.tQS + task.syncIdx)};"""
        elif kind == 1:
            anchor = """          __syncthreads();
          if (!threadIdx.x) {
            constexpr int bM = cute::get<0>(typename TileGEMM1::TileShape{});"""
        else:
            anchor = """          tileCoord);
        }
        break;"""
        marker = f"""
          harness_task_end(harness_begin, {kind}, reinterpret_cast<uint64_t>({base}),
            {"task.combineTileIdx()" if kind == 2 else "task.tileIdx"}, task.tileSize(),
            cute::get<0>(typename {tiler}::TileShape{{}}),
            cute::get<1>(typename {tiler}::TileShape{{}}), {stride},
            reinterpret_cast<uint64_t>({"tokens" if kind == 2 else "task.aData"}),
            reinterpret_cast<uint64_t>({"moeOutput" if kind == 2 else "task.cData[" + str(kind) + "]"}));
"""
        if kind in (0, 1):
            text = replace_once(text, anchor, anchor.replace("          if (!threadIdx.x)", marker + "          if (!threadIdx.x)", 1))
        else:
            text = replace_once(text, anchor, "          tileCoord);\n          __syncthreads();" + marker + "        }\n        break;")
    processor_path.write_text(text)
    dispatch_path = destination / "flashmoe/dispatch.cuh"
    text = dispatch_path.read_text()
    # Single-GPU only: all payload pointers and clocks belong to this GPU.
    # The generated TU already includes the tracing header before FlashMoE.
    anchor = """          if (shouldNotify) {
            // let's finalize this transfer."""
    text = replace_once(text, anchor, """          if (shouldNotify) {
            if (world == 1 && harness_trace_state.records) {
              harness_task_end(sm_profiler_get_timestamp(), 3, reinterpret_cast<uint64_t>(peerHeap),
                expertIdx, routedTokens, routedTokens, H, H, 0, 0, false);
            }
            // let's finalize this transfer.""")
    dispatch_path.write_text(text)
    moe_path = destination / "flashmoe/moe.cuh"
    text = moe_path.read_text()
    text = replace_once(text, "      // call OS", "      harness_phase_begin(4);\n      // call OS")
    text = replace_once(text, "      return;", "      harness_phase_end(4);\n      return;")
    text = replace_once(text, "      // dispatch\n", "      harness_phase_begin(3);\n      // dispatch\n")
    anchor = "ctx.tokenIndices, ctx.dispatchSync, ctx.pel, flashWorkspace, stateNumber);"
    text = replace_once(text, anchor, anchor + "\n      harness_phase_end(3);")
    moe_path.write_text(text)
    return destination
