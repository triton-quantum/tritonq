# Triton-Quantum (`tritonq`)

Standalone Triton kernels for quantum simulation. The source for this snapshot
comes from [FlagQuantum de1f897be65c](https://github.com/flagos-ai/FlagQuantum/tree/de1f897be65c510f4aee02d03300f4c595785ba0/flagquantum/simulation/kernels/triton).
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
from tritonq.statevector.diagonal import apply_complex64_local_diagonal

state = torch.tensor([[1, 0, 0, 1]], device="cuda", dtype=torch.complex64)
state /= 2**0.5
diagonal = torch.tensor([1, -1], device="cuda", dtype=torch.complex64)
result = apply_complex64_local_diagonal(state, diagonal, qubits=(0,))
```

This diagonal operation takes a contiguous batched statevector in complex64
and supports one or two qubits. Qubit zero is the most significant statevector
bit. The diagonal launch is forward-only. The MPS one-site and complex BMM
wrappers also provide backward implementations.

Ordinary kernels load with a compatible Triton installation. The optional
`tritonq.extensions.tle` source requires a compatible FlagTree TLE toolchain.

## Development

Run `python -m pytest -q` after installing the test extra. Accelerator tests
skip when the necessary device or compiler is unavailable. `NOTICE` records
the upstream revision. Keep mirrored source changes in FlagQuantum and copy
the full source directory from a merged upstream revision.

Apache-2.0. See `LICENSE` and `NOTICE`.
