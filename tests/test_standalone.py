"""Standalone package and optional TLE checks."""

import subprocess
import sys

import pytest


def test_import_does_not_load_the_compiler_or_optional_extensions():
    probe = """
import sys
import tritonq

assert 'flagquantum' not in sys.modules
assert 'triton' not in sys.modules
assert 'tritonq.extensions' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        timeout=30,
    )


def test_optional_tle_gate_matches_the_reference():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    pytest.importorskip("triton.experimental.tle")
    from tritonq.extensions.tle.statevector.gates import launch_complex64_local_1q_tle

    state = torch.arange(2048, device="cuda", dtype=torch.float32).to(torch.complex64)
    state = state.reshape(2, 1024)
    x = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.complex64)
    output = torch.empty_like(state)
    actual = launch_complex64_local_1q_tle(state, x, bit_position=5, output=output)
    assert actual is output
    expected = state[:, torch.arange(1024, device="cuda") ^ (1 << 5)]
    torch.testing.assert_close(actual, expected)
