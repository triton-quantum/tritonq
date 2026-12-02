# Triton-Quantum (`tritonq`)

Quantum simulation kernels extracted from [FlagQuantum](https://github.com/flagos-ai/FlagQuantum).

This initial alpha release provides a working NumPy reference operation and an
existing Triton kernel for one- and two-qubit diagonal gates on batched
statevectors. It is a small standalone extraction, not the full FlagQuantum
simulator. The API may change during alpha development.

## Installation

```bash
pip install --pre tritonq
```

For the Triton kernel, install a device-compatible PyTorch and Triton stack.
For a standard Linux x86-64 CUDA environment, the optional extra is:

```bash
pip install --pre 'tritonq[cuda]'
```

## CPU reference example

```python
import numpy as np
from tritonq import apply_diagonal_reference

bell = np.array([[1, 0, 0, 1]], dtype=np.complex64) / np.sqrt(2)
result = apply_diagonal_reference(bell, [1, -1], qubits=(0,))
# result: [[1/sqrt(2), 0, 0, -1/sqrt(2)]]
```

## Triton example

```python
import torch
from tritonq.kernels.diagonal import apply_complex64_local_diagonal

state = torch.tensor([[1, 0, 0, 1]], device='cuda', dtype=torch.complex64) / 2**0.5
diagonal = torch.tensor([1, -1], device='cuda', dtype=torch.complex64)
result = apply_complex64_local_diagonal(state, diagonal, qubits=(0,))
```

Qubit 0 is the most significant statevector bit. For a two-qubit diagonal, the
first qubit in the tuple contributes the most significant operator-basis bit.
The kernel requires a contiguous `complex64` state of shape `[batch, 2**n]`,
accepts shared or batch-specific diagonals, and is forward-only (no autograd).

## Hardware scope

The extracted kernel retains its upstream `cuda` device check and requires a
compatible Triton backend. This alpha package has no independent certification
for domestic accelerators. FlagQuantum's broader hardware support must not be
inferred to apply automatically to this standalone extraction. GPU correctness
tests are included and skip explicitly when PyTorch, Triton, or CUDA is absent.

## Development

```bash
pip install -e '.[test]'
python -m pytest -q
python -m pip install build twine
python -m build
python -m twine check dist/*
```

The initial release is `0.1.0a1`. Release publishing is manual; CI tests and
builds artifacts without publishing automatically.

## License and provenance

Apache-2.0. See LICENSE and NOTICE for the upstream revision and extraction
details. This repository does not change the FlagQuantum upstream repository.
