"""Start NVSHMEM with nothing else loaded: no torch, no FlashMoE kernels. Diagnostic for the 2-node crash.

    srun -N 2 --ntasks-per-node=1 --gpus-per-node=1 python nvshmem_init_test.py

Rank 0 makes the unique id and mpi4py broadcasts it, the same way flashmoe/cb.py does without torch.
Prints one line per rank if init and finalize both work.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import socket

import cuda.core as cuda
import nvshmem.core as nvshmem
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, nranks = comm.Get_rank(), comm.Get_size()
dev = cuda.Device(0)  # one GPU per task
dev.set_current()
uid = nvshmem.get_unique_id() if rank == 0 else nvshmem.get_unique_id(empty=True)
uid = comm.bcast(uid, root=0)
print(f"rank {rank}/{nranks} on {socket.gethostname()}: calling nvshmem.init", flush=True)
nvshmem.init(device=dev, uid=uid, rank=rank, nranks=nranks, initializer_method="uid")
print(f"rank {rank}: nvshmem.init OK", flush=True)
comm.Barrier()
nvshmem.finalize()
print(f"rank {rank}: nvshmem.finalize OK", flush=True)
