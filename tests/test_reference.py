import numpy as np
import pytest

from tritonq.reference import apply_diagonal_reference


def test_z_on_bell_state():
    state = np.array([[1, 0, 0, 1]], dtype=np.complex64) / np.sqrt(2)
    original = state.copy()
    result = apply_diagonal_reference(state, [1, -1], qubits=(0,))
    np.testing.assert_allclose(result, [[1 / np.sqrt(2), 0, 0, -1 / np.sqrt(2)]])
    np.testing.assert_array_equal(state, original)


@pytest.mark.parametrize("qubits", [(0,), (2,), (0, 2), (2, 0)])
def test_against_independent_dense_operator(qubits):
    rng = np.random.default_rng(42)
    state = rng.normal(size=(3, 8)) + 1j * rng.normal(size=(3, 8))
    diagonal = np.exp(1j * rng.normal(size=(3, 2 ** len(qubits))))
    expected = np.empty_like(state)
    for batch in range(3):
        entries = []
        for amplitude in range(8):
            bits = format(amplitude, "03b")
            local = int("".join(bits[q] for q in qubits), 2)
            entries.append(diagonal[batch, local])
        expected[batch] = np.diag(entries) @ state[batch]
    result = apply_diagonal_reference(state, diagonal, qubits=qubits)
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), np.linalg.norm(state, axis=1))


@pytest.mark.parametrize("diagonal", [[1, -1], [[1, -1]]])
def test_shared_diagonal(diagonal):
    result = apply_diagonal_reference(np.ones((2, 4)), diagonal, qubits=(1,))
    np.testing.assert_array_equal(result, [[1, -1, 1, -1], [1, -1, 1, -1]])


@pytest.mark.parametrize("state,diagonal,qubits", [
    (np.ones((1, 3)), [1, -1], (0,)),
    (np.ones((0, 4)), [1, -1], (0,)),
    (np.ones((1, 4)), [1, -1], (2,)),
    (np.ones((1, 4)), [1, 1, 1, 1], (0, 0)),
    (np.ones((1, 4)), [1, 1, 1], (0,)),
])
def test_invalid_inputs(state, diagonal, qubits):
    with pytest.raises(ValueError):
        apply_diagonal_reference(state, diagonal, qubits=qubits)
