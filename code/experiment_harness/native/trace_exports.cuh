// Included after FlashMoE and pybind declarations in the generated translation unit.
struct HarnessHostTrace {
  HarnessTraceState state{};
  sm_profiler_buffer_t sm = nullptr;
};
static HarnessHostTrace harness_host_trace;

static py::dict harness_trace_begin(const std::uintptr_t raw_ctx, unsigned capacity,
                                   const std::uintptr_t stream_ptr) {
  if (harness_host_trace.state.records) throw std::runtime_error("Trace already active");
  if (capacity < 1) throw std::invalid_argument("Trace capacity must be positive");
  const auto& ctx = *reinterpret_cast<const flashmoe::Context*>(raw_ctx);
  auto& h = harness_host_trace;
  h.state.blocks = ctx.blocks;
  h.state.capacity = capacity;
  const size_t record_bytes = sizeof(HarnessTaskRecord) * size_t(ctx.blocks) * capacity;
  CHECK_CUDA(cudaMalloc(&h.state.records, record_bytes));
  CHECK_CUDA(cudaMalloc(&h.state.counts, sizeof(uint32_t) * ctx.blocks));
  CHECK_CUDA(cudaMalloc(&h.state.window, sizeof(uint64_t) * 2));
  CHECK_CUDA(cudaMemset(h.state.counts, 0, sizeof(uint32_t) * ctx.blocks));
  h.sm = sm_profiler_create_buffer(ctx.blocks, 1, capacity + 2, 1);
  if (!h.sm) throw std::runtime_error("SM-profiler allocation failed");
  sm_profiler_register_event(h.sm, 0, "GEMM0");
  sm_profiler_register_event(h.sm, 1, "GEMM1");
  sm_profiler_register_event(h.sm, 2, "combine");
  sm_profiler_register_event(h.sm, 3, "dispatch");
  sm_profiler_register_event(h.sm, 4, "scheduler");
  sm_profiler_init_buffer(h.sm);
  h.state.sm_buffer = sm_profiler_get_device_ptr(h.sm);
  CHECK_CUDA(cudaMemcpyToSymbol(harness_trace_state, &h.state, sizeof(h.state)));
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  harness_trace_marker<<<1,1,0,stream>>>(h.state.window, 0);
  py::dict d;
  d["task_records_bytes"] = record_bytes;
  d["task_counts_bytes"] = sizeof(uint32_t) * ctx.blocks;
  d["window_bytes"] = sizeof(uint64_t) * 2;
  // Upstream layout: two u64 headers + aligned counters + active table + 40-byte events.
  d["sm_profiler_bytes"] = size_t(16) + ((size_t(ctx.blocks) * 4 + 7) / 8) * 8
      + size_t(ctx.blocks) * SM_PROFILER_MAX_EVENT_TYPES * 4 + size_t(ctx.blocks) * (capacity + 2) * 40;
  return d;
}

static py::dict harness_trace_end(const std::uintptr_t stream_ptr, const std::string& sm_path) {
  auto& h = harness_host_trace;
  if (!h.state.records) throw std::runtime_error("No active trace");
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  harness_trace_marker<<<1,1,0,stream>>>(h.state.window, 1);
  CHECK_CUDA(cudaStreamSynchronize(stream));
  HarnessTraceState disabled{};
  CHECK_CUDA(cudaMemcpyToSymbol(harness_trace_state, &disabled, sizeof(disabled)));
  std::vector<uint32_t> counts(h.state.blocks), sm_counts(h.state.blocks);
  uint64_t window[2];
  CHECK_CUDA(cudaMemcpy(counts.data(), h.state.counts, counts.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(sm_counts.data(), h.state.sm_buffer+2, sm_counts.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(window, h.state.window, sizeof(window), cudaMemcpyDeviceToHost));
  bool overflow = false;
  py::list rows;
  for (uint32_t block = 0; block < h.state.blocks; ++block) {
    if (counts[block] > h.state.capacity || sm_counts[block] > h.state.capacity + 2) overflow = true;
    const auto used = std::min(counts[block], h.state.capacity);
    std::vector<HarnessTaskRecord> records(used);
    if (used) CHECK_CUDA(cudaMemcpy(records.data(), h.state.records + size_t(block)*h.state.capacity,
                                   used*sizeof(HarnessTaskRecord), cudaMemcpyDeviceToHost));
    for (const auto& r : records) {
      py::dict row;
      row["begin_ns"] = r.begin_ns; row["end_ns"] = r.end_ns; row["base"] = r.base;
      row["input_base"] = r.input_base; row["output_base"] = r.output_base;
      row["kind"] = r.kind; row["tile"] = r.tile; row["rows"] = r.rows;
      row["tile_m"] = r.tile_m; row["tile_n"] = r.tile_n; row["stride"] = r.stride;
      row["block"] = r.block; row["sm"] = r.sm;
      rows.append(row);
    }
  }
  const auto export_status = sm_profiler_export_to_file(h.sm, sm_path.c_str());
  sm_profiler_destroy_buffer(h.sm);
  CHECK_CUDA(cudaFree(h.state.records)); CHECK_CUDA(cudaFree(h.state.counts)); CHECK_CUDA(cudaFree(h.state.window));
  h = HarnessHostTrace{};
  if (export_status != 0) throw std::runtime_error("SM-profiler trace export failed");
  py::dict d;
  d["records"] = rows; d["overflow"] = overflow; d["start_ns"] = window[0]; d["end_ns"] = window[1];
  return d;
}
