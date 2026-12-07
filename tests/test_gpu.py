import numpy as np
import pytest

from tritonq.reference import apply_diagonal_reference

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")


@pytest.mark.parametrize("qubits", [(0,), (2,), (0, 2), (2, 0)])
def test_triton_against_dense_reference(qubits):
    from tritonq.statevector.diagonal import apply_complex64_local_diagonal

    rng = np.random.default_rng(7)
    state = (rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))).astype(np.complex64)
    diagonal = np.exp(1j * rng.normal(size=(2, 2 ** len(qubits)))).astype(np.complex64)
    expected = apply_diagonal_reference(state, diagonal, qubits=qubits)
    actual = apply_complex64_local_diagonal(
        torch.from_numpy(state).cuda(), torch.from_numpy(diagonal).cuda(), qubits=qubits
    ).cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
