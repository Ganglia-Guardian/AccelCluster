import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vocabulary import normalised_affinity  # noqa: E402


def _naive(r):
    W = r.T @ r
    d = np.sqrt(np.diag(W))
    return W / np.outer(d, d)


def test_affinity_matches_the_definition():
    r = np.random.default_rng(0).dirichlet(np.ones(4), size=200)
    np.testing.assert_allclose(normalised_affinity(r), _naive(r))


def test_affinity_survives_a_state_with_tiny_responsibilities():
    r = np.random.default_rng(0).dirichlet(np.ones(4), size=200)
    tiny = r.copy()
    tiny[:, 2] *= 1e-200  # a state with stationary probability 0: its squares underflow
    with np.errstate(all="ignore"):
        assert not np.isfinite(_naive(tiny)).all()  # what vocabulary.py computed before amendment 2
    np.testing.assert_allclose(normalised_affinity(tiny), _naive(r))


def test_affinity_refuses_a_state_with_no_responsibility():
    r = np.ones((5, 3))
    r[:, 1] = 0
    with pytest.raises(ValueError, match=r"states \[2\]"):
        normalised_affinity(r)
