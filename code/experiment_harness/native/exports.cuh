// Host-side exports added to FlashMoE's generated bindings by the harness.
// Requested payload sizes mirror bootstrap.cuh; they exclude allocator overhead.
static py::list harness_allocations(const std::uintptr_t raw_ctx) {
  const auto& c = *reinterpret_cast<const flashmoe::Context*>(raw_ctx);
  const size_t roundEC = cute::ceil_div(c.EC, c.bM) * c.bM;
  const size_t tilesM = roundEC / c.bM;
  const size_t tilesN0 = cute::ceil_div(c.I, c.bN0);
  const size_t tilesN1 = cute::ceil_div(c.H, c.bN1);
  const auto subscriberCount = threads - flashmoe::WARP_SIZE;
  const auto processors = c.blocks - 1;
  const auto tq = flashmoe::subscriberTQLength<flashmoe::WARP_SIZE>(
    c.world, c.nLx, tilesM, c.E, tilesN0, tilesN1, subscriberCount);
  const auto secondary = flashmoe::secondaryTQLength(c.world, c.nLx, tilesM, tilesN1);
  py::list rows;
  auto add = [&](const char* id, const char* cls, size_t bytes, const char* allocator) {
    py::dict row;
    row["allocation_id"] = id;
    row["buffer_class"] = cls;
    row["bytes"] = bytes;
    row["allocator"] = allocator;
    row["source"] = "native_context_payload_formula";
    row["scope"] = "flashmoe_workspace";
    rows.append(row);
  };
  add("signals", "communication_metadata", sizeof(uint64_t) * (c.world * c.nLx + c.E * tilesM * tilesN1), "nvshmem_calloc");
  // Shared dispatch/combine backing storage is counted exactly once.
  add("sym_heap", "dispatch_combine_heap", sizeof(Element) * flashmoe::HEAP_STAGES * flashmoe::HEAP_CELLS * size_t(c.world) * c.nLx * roundEC * c.H, "nvshmem_malloc");
  add("task_queues", "scheduler_metadata", sizeof(flashmoe::Task) * (tq + secondary), "cudaMallocAsync");
  add("gemm0_staging", "expert_workspace", sizeof(Element) * size_t(c.world) * c.nLx * roundEC * c.I, "cudaMallocAsync");
  add("consumer_bitmap", "bookkeeping", sizeof(flashmoe::BitSet) * flashmoe::nSI(c.E * tilesM * tilesN1, subscriberCount), "cudaMallocAsync");
  add("producer_bitmap", "bookkeeping", sizeof(uint8_t) * c.world * c.nLx * tilesM * tilesN1, "cudaMallocAsync");
  add("pel", "bookkeeping", sizeof(flashmoe::PEL) * c.E, "cudaMallocAsync");
  add("pli", "bookkeeping", sizeof(flashmoe::PLI) * c.world, "cudaMallocAsync");
  add("eli", "bookkeeping", sizeof(flashmoe::ELI) * c.E, "cudaMallocAsync");
  add("lxi", "bookkeeping", sizeof(flashmoe::LXI) * c.nLx, "cudaMallocAsync");
  add("token_indices", "routing_metadata", sizeof(flashmoe::TPS) * c.E * roundEC, "cudaMallocAsync");
  add("tq_signals", "scheduler_metadata", sizeof(flashmoe::TQSignal) * processors, "cudaMallocAsync");
  add("dispatch_sync", "communication_metadata", sizeof(unsigned) * c.E, "cudaMallocAsync");
  add("global_tq_heads", "scheduler_metadata", sizeof(unsigned) * c.world * c.nLx * tilesM, "cudaMallocAsync");
  add("tile_sync", "scheduler_metadata", sizeof(unsigned) * c.world * c.nLx * tilesM, "cudaMallocAsync");
  add("status_queue", "scheduler_metadata", sizeof(unsigned) * processors, "cudaMallocAsync");
  add("state_numbers", "scheduler_metadata", sizeof(uint8_t) * c.blocks, "cudaMallocAsync");
  return rows;
}

static py::dict harness_layout(const std::uintptr_t raw_ctx) {
  const auto& c = *reinterpret_cast<const flashmoe::Context*>(raw_ctx);
  py::dict d;
  d["expert_peer_capacity"] = c.EC;
  d["rounded_expert_peer_capacity"] = cute::ceil_div(c.EC, c.bM) * c.bM;
  d["tile_m"] = c.bM;
  d["blocks"] = c.blocks;
  d["threads_per_block"] = threads;
  d["dynamic_shared_bytes_per_block"] = c.smemSize;
  d["gemm0_staging_address"] = reinterpret_cast<std::uintptr_t>(c.GEMM0Staging);
  d["sym_heap_address"] = reinterpret_cast<std::uintptr_t>(c.symHeap);
  return d;
}

static void harness_set_routes(const std::uintptr_t raw_ctx,
    const std::vector<std::vector<int>>& ids, const std::uintptr_t expert_counts,
    const std::uintptr_t stream_ptr) {
  const auto& c = *reinterpret_cast<const flashmoe::Context*>(raw_ctx);
  if (ids.size() != c.S) throw std::invalid_argument("route token count != S");
  const size_t stride = cute::ceil_div(c.EC, c.bM) * c.bM;
  std::vector<flashmoe::TPS> table(c.E * stride);
  std::vector<int> counts(c.E, 0);
  for (size_t token = 0; token < ids.size(); ++token) {
    if (ids[token].size() != topK) throw std::invalid_argument("route count != topK");
    std::vector<bool> seen(c.E, false);
    for (int expert : ids[token]) {
      if (expert < 0 || expert >= c.E || seen[expert])
        throw std::invalid_argument("invalid/duplicate expert");
      seen[expert] = true;
      const auto index = counts[expert]++;
      if (index >= c.EC) throw std::invalid_argument("capacity overflow: refusing token drops");
      table[expert * stride + index] = flashmoe::TPS{static_cast<uint32_t>(token), 1.f / topK};
    }
  }
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  CHECK_CUDA(cudaMemcpyAsync(c.tokenIndices, table.data(), table.size() * sizeof(flashmoe::TPS), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(reinterpret_cast<void*>(expert_counts), counts.data(), counts.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  // Host vectors must outlive both copies. This setup is outside all timed steps.
  CHECK_CUDA(cudaStreamSynchronize(stream));
}
