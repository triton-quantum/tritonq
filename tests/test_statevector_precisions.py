"""Standalone precision cases from FlagQuantum a10f0b411a331a8924883d9ba4de23df923bc525."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _batched_matrix_reference(state, matrix, bits):
    n_qubits = state.shape[1].bit_length() - 1
    target = tuple(n_qubits - bit for bit in bits)
    axes = (
        0,
        *(axis for axis in range(1, n_qubits + 1) if axis not in target),
        *target,
    )
    inverse = tuple(axes.index(axis) for axis in range(len(axes)))
    batch = state.shape[0]
    width = 1 << len(bits)
    blocks = state.reshape((batch,) + (2,) * n_qubits).permute(axes)
    result = torch.einsum("bij,bkj->bki", matrix, blocks.reshape(batch, -1, width))
    return result.reshape(blocks.shape).permute(inverse).reshape_as(state)


@pytest.mark.parametrize("bits", [(0,), (4,), (0, 4), (4, 0)])
def test_batched_matrix_native_double(bits):
    from tritonq.statevector.batched_matrix import apply

    if torch.version.cuda is None:
        pytest.skip("native FP64 on NVIDIA CUDA required")
    generator = torch.Generator().manual_seed(117)
    case = {"generator": generator, "dtype": torch.complex128}
    width = 1 << len(bits)
    state = torch.randn(2, 32, **case)
    matrix = torch.randn(2, width, width, **case)
    expected = _batched_matrix_reference(state, matrix, bits)
    actual = apply(state.cuda(), matrix.cuda(), bit_positions=bits)
    assert isinstance(actual, torch.Tensor)
    assert actual.dtype == torch.complex128
    torch.testing.assert_close(actual.cpu(), expected, rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("bits", [(0,), (1, 0)])
def test_batched_matrix_mixed_accumulation(bits):
    from tritonq.statevector.batched_matrix import apply

    if torch.version.cuda is None:
        pytest.skip("native FP64 on NVIDIA CUDA required")
    width = 1 << len(bits)
    state = torch.zeros(1, width, dtype=torch.complex64, device="cuda")
    state[0, 0] = 2**24 - 1j
    state[0, 1] = -(2**24)
    matrix = torch.eye(width, dtype=state.dtype, device=state.device).unsqueeze(0)
    matrix[0, 0, :2] = torch.tensor([1 + 1j, 1], dtype=state.dtype, device=state.device)
    actual = apply(state, matrix, bit_positions=bits, accumulation_dtype=torch.float64)
    assert isinstance(actual, torch.Tensor)
    assert actual.dtype == torch.complex64
    assert actual[0, 0].real.item() == 1.0
    expected = _batched_matrix_reference(
        state.cpu().cdouble(), matrix.cpu().cdouble(), bits
    )
    torch.testing.assert_close(actual.cpu(), expected.cfloat(), rtol=0, atol=0)


@pytest.mark.parametrize("bits", [(0,), (4,), (0, 4), (4, 0)])
def test_batched_matrix_double_single(bits):
    from tritonq.statevector.batched_matrix import apply

    generator = torch.Generator().manual_seed(127)
    case = {"generator": generator, "dtype": torch.complex128}
    width = 1 << len(bits)
    state = torch.randn(2, 32, **case)
    matrix = torch.randn(2, width, width, **case)
    sh, mh = state.cfloat(), matrix.cfloat()
    sl, ml = (state - sh).cfloat(), (matrix - mh).cfloat()

    result = apply((sh.cuda(), sl.cuda()), (mh.cuda(), ml.cuda()), bit_positions=bits)
    assert isinstance(result, tuple)
    high, low = result
    actual = high.cpu().cdouble() + low.cpu().cdouble()
    expected = _batched_matrix_reference(state, matrix, bits)
    assert high.dtype == low.dtype == torch.complex64
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)

    rounded = apply(
        sh.cuda(), mh.cuda(), bit_positions=bits, arithmetic="double_single"
    )
    assert isinstance(rounded, torch.Tensor)
    expected_rounded = _batched_matrix_reference(
        sh.cdouble(), mh.cdouble(), bits
    ).cfloat()
    torch.testing.assert_close(rounded.cpu(), expected_rounded, rtol=2e-7, atol=2e-7)
    with pytest.raises(ValueError, match="Double-Single requires FP32"):
        apply(
            sh.cuda(),
            mh.cuda(),
            bit_positions=bits,
            arithmetic="double_single",
            compute_dtype=torch.float64,
        )


@pytest.mark.parametrize("storage", ["single", "double", "double_single"])
@pytest.mark.parametrize(
    "operation,bits",
    [("cx", (4, 0)), ("swap", (0, 1)), ("swap", (0, 4)), ("swap", (3, 4))],
)
def test_permutation_preserves_raw_words(storage, operation, bits):
    from tritonq.statevector.permutation import (
        apply_cx_inplace,
        apply_swap_inplace,
    )

    words = 2 if storage == "double" else 1
    dtype = torch.complex128 if words == 2 else torch.complex64
    raw = torch.arange(2 * 32 * words, device="cuda", dtype=torch.int64)
    raw = raw.reshape(2, 32 * words) | 0x7FF8000000000000
    indices = torch.arange(32, device="cuda")
    first, second = bits
    if operation == "cx":
        selected = indices ^ (((indices >> first) & 1) << second)
        launcher = apply_cx_inplace
    else:
        changed = ((indices >> first) ^ (indices >> second)) & 1
        selected = indices ^ (changed << first) ^ (changed << second)
        launcher = apply_swap_inplace
    reference = raw.reshape(2, 32, words)[:, selected, :].reshape_as(raw)
    state = raw.view(dtype)
    if storage == "double_single":
        lower = raw.bitwise_not()
        operands = (state, lower.view(dtype))
        assert launcher(operands, *bits) is operands
        torch.testing.assert_close(lower, reference.bitwise_not(), rtol=0, atol=0)
    else:
        assert launcher(state, *bits) is state
    torch.testing.assert_close(raw, reference, rtol=0, atol=0)
