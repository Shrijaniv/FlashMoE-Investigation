#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include "sm_profiler.h"

struct HarnessTaskRecord {
  uint64_t begin_ns, end_ns, base, input_base, output_base;
  uint32_t kind, tile, rows, tile_m, tile_n, stride, block, sm;
};
struct HarnessTraceState {
  HarnessTaskRecord* records;
  uint32_t* counts;
  uint64_t* window;
  uint64_t* sm_buffer;
  uint32_t blocks, capacity;
};
__device__ HarnessTraceState harness_trace_state{};

__device__ __forceinline__ uint64_t harness_task_begin(uint32_t kind) {
  if (threadIdx.x != 0 || harness_trace_state.records == nullptr) return 0;
  sm_profiler_event_start(harness_trace_state.sm_buffer, kind, true);
  return sm_profiler_get_timestamp();
}

__device__ __forceinline__ void harness_task_end(uint64_t begin, uint32_t kind,
    uint64_t base, uint32_t tile, uint32_t rows, uint32_t tile_m,
    uint32_t tile_n, uint32_t stride, uint64_t input_base=0, uint64_t output_base=0,
    bool close_sm_range=true) {
  if (threadIdx.x != 0 || harness_trace_state.records == nullptr) return;
  const auto end = sm_profiler_get_timestamp();
  auto& state = harness_trace_state;
  const auto block = static_cast<uint32_t>(blockIdx.x);
  const auto slot = state.counts[block]++;
  if (slot < state.capacity) {
    state.records[size_t(block) * state.capacity + slot] = HarnessTaskRecord{
      begin, end, base, input_base, output_base, kind, tile, rows, tile_m, tile_n, stride, block, sm_profiler_get_smid()};
  }
  if (close_sm_range) sm_profiler_event_end(state.sm_buffer, kind, true);
}

__device__ __forceinline__ void harness_phase_begin(uint32_t kind) {
  if (threadIdx.x == 0 && harness_trace_state.records)
    sm_profiler_event_start(harness_trace_state.sm_buffer, kind, true);
}
__device__ __forceinline__ void harness_phase_end(uint32_t kind) {
  if (threadIdx.x == 0 && harness_trace_state.records)
    sm_profiler_event_end(harness_trace_state.sm_buffer, kind, true);
}
__global__ void harness_trace_marker(uint64_t* window, int index) {
  if (threadIdx.x == 0) window[index] = sm_profiler_get_timestamp();
}
