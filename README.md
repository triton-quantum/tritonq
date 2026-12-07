# Triton-Quantum (`tritonq`)

Standalone Triton kernels for quantum simulation. The source for this snapshot
comes from [FlagQuantum a10f0b411a33](https://github.com/flagos-ai/FlagQuantum/tree/a10f0b411a331a8924883d9ba4de23df923bc525/flagquantum/simulation/kernels/triton).
The mirrored package provides `statevector`, `mps`, `numerics`, and the optional
FlagTree TLE extension. FlagQuantum develops and validates the in-tree kernels
first, then synchronizes them downstream.

## Installation

Install the published alpha with `pip install --pre tritonq`. To try the source
snapshot in this checkout, use `pip install -e '.[cuda,test]'` with a compatible
PyTorch, Triton, and NVIDIA CUDA environment.

The standalone NumPy reference remains available on CPU.

```python
import numpy as np
from tritonq.reference import apply_diagonal_reference

bell = np.array([[1, 0, 0, 1]], dtype=np.complex64) / np.sqrt(2)
result = apply_diagonal_reference(bell, [1, -1], qubits=(0,))
```

## CUDA example

```python
import torch
from tritonq.statevector.diagonal import apply

state = torch.tensor([[1, 0, 0, 1]], device="cuda", dtype=torch.complex64)
state /= 2**0.5
diagonal = torch.tensor([1, -1], device="cuda", dtype=torch.complex64)
result = apply(state, diagonal, qubits=(0,), compute_dtype=torch.float32)
```

This diagonal operation takes a contiguous batched statevector in complex64
and supports one or two qubits. Qubit zero is the most significant statevector
bit. The diagonal launch is forward-only. The MPS one-site and complex BMM
wrappers also provide backward implementations.

The source snapshot also provides `statevector.batched_matrix.apply` for
per-row dense matrices on one or two bits. The experimental entry point
supports native complex64 and complex128, mixed FP64 accumulation, and
Double-Single arithmetic. Native complex128 and mixed FP64 accumulation
require FP64 support. Double-Single uses two FP32 words.

`statevector.permutation.apply_cx_inplace` and `apply_swap_inplace`
reorder complex64, complex128, or paired Double-Single storage in place.
These entry points address state-index bits with bit zero least significant.

Ordinary kernels load with a compatible Triton installation. The optional
`tritonq.extensions.tle` source requires a compatible FlagTree TLE toolchain.

## Development

Run `python -m pytest -q` after installing the test extra. Accelerator tests
skip when the necessary device or compiler is unavailable. `NOTICE` records
the upstream revision. Keep mirrored source changes in FlagQuantum and copy
the full source directory from a merged upstream revision.

Apache-2.0. See `LICENSE` and `NOTICE`.
