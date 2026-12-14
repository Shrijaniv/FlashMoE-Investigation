//
// In-kernel event recording for the memory timelines. Uses sm-profiler's buffer layout and
// device calls. With FLASHMOE_PROFILE undefined, every function here is empty.
//
// sm-profiler events carry no payload, so each event also gets a uint4 tag in a parallel
// array with the same [block][warp][event] indexing. flashmoe/prof.py owns both buffers.
//

#ifndef FLASHMOE_PROF_CUH
#define FLASHMOE_PROF_CUH
#include <cstdint>
#include <cuda_runtime.h>

namespace flashmoe::prof {
  // keep in sync with flashmoe/prof.py
  enum Event : uint32_t {
    block = 0, // whole thread block
    dispatch = 1,
    gemm0 = 2, // tag: syncIdx, tileIdx, tileSize, localExpert | peer << 16
    gemm1 = 3, // tag: same as gemm0
    combine = 4, // tag: expert, tokenBatchStart, tileSize, combineTileIdx | owner << 16
    inboxArrive = 5, // tag: localExpert, peer, routedTokens, 0
    combineArrive = 6, // one bM x bN1 tile. tag: same as combine
    combineArriveRow = 7, // a whole row of tiles, from an RDMA peer. tag: same as combine
  };

  __device__ __forceinline__
  uint4 taskTag(const uint& a, const uint& b, const uint& c, const uint& lo, const uint& hi) {
    return uint4{a, b, c, lo | (hi << 16)};
  }

#if defined(FLASHMOE_PROFILE)
  // Set by prof_set in the bindings. Null means recording is off.
  static __device__ uint64_t* buffer = nullptr;
  static __device__ uint4* tags = nullptr;

  __device__ __forceinline__
  void writeTag(const __SmProfilerBufferInfo& info, const uint32_t& eventId, const uint4& tag) {
    const size_t group = static_cast<size_t>(sm_profiler_get_block_idx()) * info.num_groups + sm_profiler_get_warp_id();
    tags[group * info.max_events_per_group + eventId] = tag;
  }

  // Thread 0 only, so sm-profiler's non-atomic per-warp counter is safe here.
  __device__ __forceinline__
  void rangeStart(const Event& e, const uint4& tag = uint4{0, 0, 0, 0}) {
    auto* b = buffer;
    if (b == nullptr || threadIdx.x != 0) return;
    sm_profiler_event_start(b, e, true);
    auto info = __sm_profiler_parse_buffer(b);
    if (!info.enabled) return;
    const auto group = sm_profiler_get_block_idx() * info.num_groups + sm_profiler_get_warp_id();
    const auto eventId = info.counters[group] - 1;
    if (eventId < info.max_events_per_group) writeTag(info, eventId, tag);
  }

  __device__ __forceinline__
  void rangeEnd(const Event& e) {
    auto* b = buffer;
    if (b == nullptr || threadIdx.x != 0) return;
    sm_profiler_event_end(b, e, true);
  }

  // Any thread. Subscribers poll per thread, so several lanes of a warp can land here together,
  // which sm_profiler_event_instant's plain counter increment can't handle.
  __device__ __forceinline__
  void instant(const Event& e, const uint4& tag) {
    auto* b = buffer;
    if (b == nullptr) return;
    auto info = __sm_profiler_parse_buffer(b);
    if (!info.enabled) return;
    const auto blockIdx_ = sm_profiler_get_block_idx();
    const auto warp = sm_profiler_get_warp_id();
    const auto eventId = atomicAdd(&info.counters[blockIdx_ * info.num_groups + warp], 1U);
    if (eventId >= info.max_events_per_group) return;
    auto* ev = __sm_profiler_get_event(info, blockIdx_, warp, eventId);
    ev->event_id = eventId;
    ev->event_no = e;
    ev->block_id = blockIdx_;
    ev->group_idx = warp;
    ev->sm_id = sm_profiler_get_smid();
    ev->type = SM_PROFILER_EVENT_TYPE_INSTANT;
    ev->st_timestamp_ns = sm_profiler_get_timestamp();
    ev->en_timestamp_ns = 0;
    writeTag(info, eventId, tag);
  }

  // Wait for the whole block, so a range ends when the slowest thread is done.
  __device__ __forceinline__
  void sync() { __syncthreads(); }
#else
  __device__ __forceinline__ void rangeStart(const Event&, const uint4& = uint4{0, 0, 0, 0}) {}
  __device__ __forceinline__ void rangeEnd(const Event&) {}
  __device__ __forceinline__ void instant(const Event&, const uint4&) {}
  __device__ __forceinline__ void sync() {}
#endif
}
#endif //FLASHMOE_PROF_CUH
