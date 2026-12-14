"""Compile the upstream kernel with extra host exports, in an isolated cache."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
from string import Template
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def clamp_small_token_kernel(src, tokens):
    if tokens >= 64:
        return src
    original = "const auto blocks = flashmoe::moe::kernelBlocks<bM, bN0, bN1>(S, H, I, numExperts, topK, blocksPerSM, numSMs);"
    if src.count(original) != 1:
        raise ValueError("Small-token scheduler clamp requires the supported FlashMoE binding layout")
    return src.replace(original, """const auto requestedBlocks = flashmoe::moe::kernelBlocks<bM, bN0, bN1>(S, H, I, numExperts, topK, blocksPerSM, numSMs);
  const auto blocks = cute::min(requestedBlocks, static_cast<decltype(requestedBlocks)>(flashmoe::scheduler::MAX_PROCESSORS + 1));""")


def source_digest(root):
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix in (".cuh", ".h", ".hpp", ".cu", ".cpp", ".py", ".cmake", ".txt") and ".git" not in path.parts:
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def install(root, cache, build_log, profile=False):
    """Replace only the in-process JIT compiler; never edit the FlashMoE checkout."""
    root, cache = Path(root).resolve(), Path(cache).resolve()
    sys.path.insert(0, str(root))
    import flashmoe
    import flashmoe.bindings as bindings
    import flashmoe.jit as jit
    if Path(flashmoe.__file__).resolve().parent.parent != root:
        raise RuntimeError("A different flashmoe package was imported before the selected checkout")
    # Upstream formats these enums directly into CUDA and module identifiers.
    # Python 3.10's default IntEnum.__str__ includes the class name; match 3.11+.
    for enum_class in (jit.Topology, jit.MLPType, jit.DataType, jit.ActivationType):
        enum_class.__str__ = lambda value: str(int(value))
    exports = (HERE / "native/exports.cuh").read_text()
    if profile:
        exports += "\n" + (HERE / "native/trace_exports.cuh").read_text()
    marker = "PYBIND11_MODULE($mod_name, m) {"
    template = getattr(bindings, "_harness_original_template", bindings.flashmoe_bindings.template)
    bindings._harness_original_template = template
    if template.count(marker) != 1:
        raise RuntimeError("Unsupported FlashMoE binding template; expected one module declaration")
    binding_defs = '''
  m.def("harness_allocations", &harness_allocations);
  m.def("harness_layout", &harness_layout);
  m.def("harness_set_routes", &harness_set_routes);
'''
    if profile:
        binding_defs += '''
  m.def("harness_trace_begin", &harness_trace_begin);
  m.def("harness_trace_end", &harness_trace_end);
'''
        template = '#include "team12_trace.cuh"\n' + template
    bindings.flashmoe_bindings = Template(template.replace(marker, exports + "\n" + marker + binding_defs))
    fingerprint = source_digest(root)
    cmake_fingerprint = source_digest(HERE / "native")
    if profile:
        cmake_fingerprint += source_digest(HERE / "vendor/sm-profiler/cuda")
        cmake_fingerprint += hashlib.sha256((HERE / "instrumentation.py").read_bytes()).hexdigest()

    def compile_module(arg, src, mod_prefix, mod_name):
        if mod_prefix == "flashmoe_moe":
            src = clamp_small_token_kernel(src, arg.tokens_per_rank)
        key = hashlib.sha256((src + fingerprint + cmake_fingerprint + sys.version + str(root)
                              + os.environ.get("HARNESS_BUILD_TAG", "default")).encode()).hexdigest()[:24]
        directory = cache / f"{mod_name}_{key}"
        directory.mkdir(parents=True, exist_ok=True)
        artifact = directory / f"{mod_name}.so"
        lock = directory / "build.lock"
        started = time.monotonic()
        acquired = False
        while not artifact.exists():
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "w") as stream:
                    json.dump({"host": socket.gethostname(), "pid": os.getpid()}, stream)
                acquired = True
                break
            except FileExistsError:
                if time.monotonic() - started > 1800:
                    raise TimeoutError(f"JIT build lock still held: {lock}. Check its owner before removing it.")
                time.sleep(1)
        if acquired:
            try:
                if not artifact.exists():
                    extra_flags = []
                    if profile:
                        from instrumentation import prepare_overlay
                        overlay = prepare_overlay(root, directory / "overlay_include")
                        extra_flags = [f"-DHARNESS_TRACE_HEADER_DIR={overlay}",
                                       f"-DSM_PROFILER_ROOT={HERE / 'vendor/sm-profiler'}"]
                    generated = directory / "bindings.cu"
                    generated.write_text(src)
                    commands = [
                        ["cmake", "-S", str(HERE / "native"), "-B", str(directory / "build"),
                         "-G", "Ninja", f"-DFLASHMOE_ROOT={root}", f"-DGENERATED_SRC={generated}",
                         f"-DTARGET_MODULE_NAME={mod_name}", f"-DARCH={arg.gpu_arch // 10}",
                         f"-DCMAKE_CUDA_ARCHITECTURES={arg.gpu_arch // 10}",
                         f"-DCPM_SOURCE_CACHE={Path.home() / '.cache' / 'cpm'}",
                         *([f"-DCPM_CUTLASS_SOURCE={os.environ['MATHDX_ROOT']}/external/cutlass"]
                           if os.environ.get("MATHDX_ROOT") else []),
                         f"-DPython_EXECUTABLE={sys.executable}", "-DCMAKE_BUILD_TYPE=Release", *extra_flags],
                        ["cmake", "--build", str(directory / "build"), "--parallel",
                         os.environ.get("HARNESS_BUILD_JOBS", "4")],
                    ]
                    with Path(build_log).open("a") as log:
                        for command in commands:
                            log.write(json.dumps(command) + "\n")
                            log.flush()
                            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                    built = next((directory / "build").glob(mod_name + "*.so"))
                    temporary = directory / f"artifact.{os.getpid()}.tmp"
                    shutil.copy2(built, temporary)
                    temporary.replace(artifact)
            finally:
                lock.unlink()
        spec = importlib.util.spec_from_file_location(mod_name, artifact)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    jit._get_compiled = compile_module
    # router.py/reference.py keep aliases to the original compiler.
    flashmoe.router._get_compiled = compile_module
    flashmoe.reference._get_compiled = compile_module
    return flashmoe, fingerprint
