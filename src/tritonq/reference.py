"""NumPy reference operations using FlagQuantum's qubit ordering."""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray


def apply_diagonal_reference(
    state: ArrayLike, diagonal: ArrayLike, *, qubits: tuple[int, ...]
) -> NDArray[np.complexfloating]:
    """Apply a one- or two-qubit diagonal to a batched statevector on CPU.

    State shape is ``[batch, 2**n]``. Qubit 0 is the most significant state
    bit. The first entry in ``qubits`` is the most significant operator bit.
    Diagonals may be shared (``[2**k]`` or ``[1, 2**k]``) or batch-specific
    (``[batch, 2**k]``). Input arrays are never modified.
    """
    values = np.asarray(state)
    factors = np.asarray(diagonal)
    if values.ndim != 2 or values.shape[0] < 1:
        raise ValueError("state must have shape [batch, 2**n] with a nonempty batch")
    count = values.shape[1]
    if count < 2 or count & (count - 1):
        raise ValueError("state amplitude count must be a power of two >= 2")
    if len(qubits) not in (1, 2):
        raise ValueError("qubits must contain one or two distinct qubit indices")
    indices = tuple(operator.index(qubit) for qubit in qubits)
    n_qubits = count.bit_length() - 1
    if len(set(indices)) != len(indices) or any(
        qubit < 0 or qubit >= n_qubits for qubit in indices
    ):
        raise ValueError("qubits must contain distinct indices within the state")
    size = 1 << len(indices)
    if factors.shape not in ((size,), (1, size), (values.shape[0], size)):
        raise ValueError("diagonal must have shape [2**k], [1, 2**k], or [batch, 2**k]")
    basis = np.zeros(count, dtype=np.intp)
    amplitudes = np.arange(count, dtype=np.intp)
    for qubit in indices:
        basis = (basis << 1) | ((amplitudes >> (n_qubits - 1 - qubit)) & 1)
    dtype = np.result_type(values.dtype, factors.dtype, np.complex64)
    return values.astype(dtype, copy=False) * factors.astype(dtype, copy=False)[..., basis]
