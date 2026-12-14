from __future__ import annotations

import threading
from pathlib import Path
from enum import IntEnum

class ContextHandle:
    __slots__ = ("_mod", "_ctx")

    def __init__(self, mod, ctx):
        self._mod = mod
        self._ctx = ctx

    @property
    def context(self):
        return self._ctx

    @property
    def mod(self):
        return self._mod

class _IntEnum(IntEnum):
    # Python < 3.11 renders str(IntEnum) as "Cls.NAME"; the JIT templates need the integer value
    __str__ = int.__repr__

class Topology(_IntEnum):
    NVLINK_ONLY = 0
    MIXED = 1

class MLPType(_IntEnum):
    GATED = 0
    VANILLA = 1

class DataType(_IntEnum):
    BF16 = 0
    FP16 = 1
    FP32 = 2
    FP64 = 3

class ActivationType(_IntEnum):
    IDENTITY = 0
    SILU = 1
    GELU = 2
    RELU = 3 # as many as CUTLASS supports

class ForwardArgs:
    # integers below are for addresses to the underlying contiguous memory of the corresponding tensor
    tokens : int # [S, H]
    expert_counts: int # [E]
    local_expert_up: int # [num_local_experts, H, I]
    local_expert_up_v: int # [num_local_experts, H, I]
    local_bias_up: int # [num_local_experts, I]
    local_bias_up_v: int # [num_local_experts, I]
    local_expert_down: int # [num_local_experts, I, H]
    local_bias_down: int # [num_local_experts, H]
    moe_out: int # [S, H]
    swish_alpha: float = 1.0
    swish_beta: float = 1.0
    stream_ptr: int
    def __init__(self,
                 mt: MLPType,
                 tokens: int,
                 expert_counts: int,
                 local_expert_up: int,
                 local_bias_up: int,
                 local_expert_down: int,
                 local_bias_down: int,
                 moe_out: int,
                 stream_ptr: int,
                 *,
                 swish_alpha: float = 1.0,
                 swish_beta: float = 1.0,
                 local_expert_up_v: int = None,
                 local_bias_up_v: int = None):
        # if GatedMLP, then mlp weights should be specified
        assert not mt == MLPType.GATED or local_expert_up_v is not None
        assert not mt == MLPType.GATED or local_bias_up_v is not None
        self.tokens = tokens
        self.expert_counts = expert_counts
        self.local_expert_up = local_expert_up
        self.local_expert_up_v = local_expert_up_v
        self.local_expert_down = local_expert_down
        self.local_bias_up = local_bias_up
        self.local_bias_up_v = local_bias_up_v
        self.local_bias_down = local_bias_down
        self.moe_out = moe_out
        self.stream_ptr = stream_ptr
        self.swish_alpha = swish_alpha
        self.swish_beta = swish_beta

class InitArgs:
    from typing import List
    data_type: DataType
    tokens_per_rank: int
    token_dim: int
    ffn_size: int
    num_experts: int
    top_k: int
    expert_map: List[int]
    rank_map: List[int]
    gpu_arch: int
    topo: Topology = Topology.MIXED
    mlp_type: MLPType
    act_type: ActivationType
    device_id: int
    ep_world: int
    ep_rank: int
    my_pe: int
    num_local_experts: int
    stream_ptr: int
    expert_peer_capacity: int

    def __init__(self,
                 data_type: DataType,
                 tokens_per_rank: int,
                 token_dim: int,
                 ffn_size: int,
                 num_experts: int,
                 top_k: int,
                 gpu_arch: int,
                 mlp_type: MLPType,
                 act_type: ActivationType,
                 stream_ptr: int,
                 device_id: int,
                 *,
                 ep_world: int = None,
                 num_local_experts: int = None,
                 ep_rank: int = None,
                 my_pe: int = None,
                 expert_map: List[int] = None,
                 rank_map: List[int] = None,
                 expert_peer_capacity: int = None) -> None:
        from math import ceil
        assert gpu_arch >= 700
        self.data_type = data_type
        self.tokens_per_rank = tokens_per_rank
        self.token_dim = token_dim
        self.ffn_size = ffn_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_map = expert_map
        self.rank_map = rank_map
        self.gpu_arch = gpu_arch
        self.mlp_type = mlp_type
        self.act_type = act_type
        self.device_id=device_id
        self.ep_world = ep_world
        self.ep_rank = ep_rank
        self.my_pe = my_pe
        self.num_local_experts = num_local_experts
        self.stream_ptr = stream_ptr
        if expert_peer_capacity is None:
            self.expert_peer_capacity = ceil(float(tokens_per_rank) / num_experts) * top_k
        else:
            self.expert_peer_capacity = expert_peer_capacity

def _verify_dirs() -> None:
    from pathlib import Path
    root = Path(__file__).resolve().parent

    if not (root / "CMakeLists.txt").exists():
        raise RuntimeError("JIT CMakeLists.txt not found at package root")

def _load_ext(mod_name: str, so_path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(mod_name, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {mod_name} from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _source_fingerprint() -> str:
    from pathlib import Path
    import hashlib

    root = Path(__file__).resolve().parent.parent
    include_dir = root / "csrc" / "include"

    h = hashlib.sha256()
    h.update(b"flashmoe-jit-v1")

    files = sorted(include_dir.glob("**/*.cuh"))

    for path in files:
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())

    return h.hexdigest()[:16]


def _get_compiled(arg: InitArgs, src: str, mod_prefix: str, mod_name: str):
    import os
    import sys
    import time
    import socket
    import shutil
    import hashlib
    import subprocess
    from pathlib import Path

    _verify_dirs()

    cache = Path(os.environ.get("FLASHMOE_CACHE_DIR", str(Path.home() / ".cache" / "flashmoe_jit")))
    cache.mkdir(parents=True, exist_ok=True)

    # the fingerprint makes edits under csrc/include rebuild instead of reusing a cached .so
    key = hashlib.sha256(
        f"{mod_name}|py{sys.version_info[:2]}|{_source_fingerprint()}|{src}".encode()
    ).hexdigest()[:16]

    build_root = cache / f"{mod_name}_{key}"
    build_root.mkdir(parents=True, exist_ok=True)

    so_path = build_root / f"{mod_name}.so"
    lock_path = build_root / ".build.lock"

    # Fast path
    if so_path.exists():
        return _load_ext(mod_name, so_path)

    # Process-unique tag for temp dirs
    host = socket.gethostname()
    pid = os.getpid()
    tid = threading.get_ident()
    uniq = f"{host}_tid{tid}_pid{pid}"

    gen_dir = build_root / f"gen_{uniq}"
    bdir = build_root / f"build_{uniq}"
    gen_dir.mkdir(exist_ok=True)
    bdir.mkdir(exist_ok=True)

    generated = gen_dir / f"{mod_prefix}_bindings.cu"
    generated.write_text(src)

    root = Path(__file__).resolve().parent.parent
    cmake_source_dir = root / "flashmoe"  # because root CMakeLists.txt lives here

    def _try_acquire_lock() -> bool:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                f.write(f"host={host}\npid={pid}\ntid={tid}\ntime={time.time()}\n")
            return True
        except FileExistsError:
            return False

    def _release_lock() -> None:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass

    def _wait_for_artifact(timeout_s: float = 1800.0, poll_s: float = 0.1):
        start = time.time()
        while True:
            if so_path.exists():
                return _load_ext(mod_name, so_path)

            if time.time() - start > timeout_s:
                raise TimeoutError(
                    f"Timed out waiting for JIT artifact {so_path} while another process was building it."
                )

            time.sleep(poll_s)

    # Try to become the builder
    have_lock = _try_acquire_lock()

    if not have_lock:
        # Another process is building. Wait for the final .so to appear.
        return _wait_for_artifact()

    try:
        # Double-check after lock acquisition in case another process finished just before us
        if so_path.exists():
            return _load_ext(mod_name, so_path)

        subprocess.run([
            "cmake", "-S", str(cmake_source_dir), "-B", str(bdir), "-G", "Ninja",
            f"-DGENERATED_SRC={generated}",
            f"-DTARGET_MODULE_NAME={mod_name}",
            f"-DCMAKE_CUDA_ARCHITECTURES={arg.gpu_arch // 10}",
            f"-DCPM_SOURCE_CACHE={Path.home() / '.cache' / 'cpm'}",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DARCH={arg.gpu_arch // 10}",
            # build the kernels from this clone; otherwise CPM fetches the v0.1.2 tag and ignores csrc/
            *([f"-DCPM_flashmoe_SOURCE={root}"] if (root / "CMakeLists.txt").exists() else []),
            # use the CUTLASS bundled with cuBLASDx; FlashMoE's pinned v4.4.1 is too old for mathdx 26.10
            *([f"-DCPM_CUTLASS_SOURCE={os.environ['MATHDX_ROOT']}/external/cutlass"]
              if os.environ.get("MATHDX_ROOT") else []),
        ], check=True)

        subprocess.run([
            "cmake", "--build", str(bdir), "--parallel"
        ], check=True)

        built = next(bdir.glob(mod_name + "*.so"))

        # Copy into a temp path in build_root, then atomically replace final path
        tmp_so = build_root / f".{mod_name}.{uniq}.tmp.so"
        shutil.copy2(built, tmp_so)
        tmp_so.replace(so_path)

    finally:
        _release_lock()

    return _load_ext(mod_name, so_path)

def tile_m_override(tokens_per_rank: int, expert_peer_capacity: int) -> int:
    """Expert-GEMM tile height from FLASHMOE_TILE_M; 0 means FlashMoE's default (getMoETileM<S>).

    unset/0: default (128 rows for S >= 128 below sm_90)
    16|32|64|128: force that tile height
    auto: smallest of 16/32/64/128 that holds one slot's capacity EC, so a slot is one tile with
          the least padding; EC > 128 keeps 128 (Mixtral is unchanged)
    """
    import os
    v = os.environ.get("FLASHMOE_TILE_M", "0").strip().lower()
    if v in ("", "0", "default"):
        return 0
    if v == "auto":
        for t in (16, 32, 64, 128):
            if expert_peer_capacity <= t:
                return t
        return 128
    t = int(v)
    if t not in (16, 32, 64, 128):
        raise ValueError(f"FLASHMOE_TILE_M={v}: use 16, 32, 64, 128 or auto")
    return t
