import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from paper1_composition import (  # noqa: E402
    ARENAS,
    TERRAIN,
    bh,
    bouts_of,
    contrasts,
    effort_classes,
    sign_flip,
    terrain_classes,
    time_checks,
)
from paper1_composition import (
    tests as run_tests,
)


def occupancy(rng, rounds=("r1", "r2"), mice=8, effect=0.1) -> pd.DataFrame:
    """Motif 1 more in 3D, motif 2 less, motif 3 unrelated to the arena, motif 4 the rest."""
    rows = {}
    for r in rounds:
        for m in range(mice):
            for a in ARENAS:
                d = effect if a in TERRAIN else 0.0
                x = np.array([0.1 + d, 0.3 - d, 0.2, 0.0]) + np.r_[rng.normal(0, 0.01, 3), 0.0]
                x[3] = 1 - x[:3].sum()
                rows[r, f"m{m}", a] = pd.Series(x, index=[1, 2, 3, 4])
    o = pd.DataFrame(rows).T
    o.index.names = ["round", "mouse", "arena"]
    return o


def test_sign_flip_and_bh():
    assert sign_flip(np.ones(8)) == pytest.approx(2 / 256)
    assert sign_flip(np.array([1.0, -1.0, 1.0, -1.0])) == 1.0
    assert np.allclose(bh(np.array([0.01, 0.04, 0.03])), [0.03, 0.04, 0.04])


def test_classes_and_round2_tests_recover_a_planted_effect():
    o = occupancy(np.random.default_rng(1))
    cls = terrain_classes(o.loc["r1"])
    assert cls.loc[1, "terrain"] == "volumetric" and cls.loc[2, "terrain"] == "planar"
    assert cls.loc[3, "terrain"] == "shared"
    cls["effort"] = ["high", "low", "medium", "low"]
    r = run_tests(o, cls, list(ARENAS))["volumetric"]
    assert r["r2"]["terrain"]["mean"] == pytest.approx(0.1, abs=0.02)
    assert r["r2"]["beyond_area"]["p"] == pytest.approx(2 / 256)
    assert r["order_check_r1_high_minus_r2_small_flat"]["mean"] == pytest.approx(0.1, abs=0.02)


def test_beyond_area_is_zero_when_3d_continues_the_area_step():
    s = pd.DataFrame([[0.1, 0.2, 0.3, 0.3, 0.3]], columns=list(ARENAS))
    assert contrasts(s)["beyond_area"].iloc[0] == pytest.approx(0.0)


def test_bouts_split_on_label_part_and_gap():
    lab = pd.DataFrame({"kin": [1, 1, 2, 2, 2, 2], "part_id": list("aaaabb"), "tba": [1, 3, 5, 5, 7, 7],
                        "t_start": [0.0, 0.3, 0.6, 5.0, 0.0, 0.3]})
    b = bouts_of(lab, "kin")
    assert b["motif"].tolist() == [1, 2, 2, 2] and b["n"].tolist() == [2, 1, 1, 2] and b["tba"].iloc[0] == 2


def test_effort_tertiles():
    b = pd.DataFrame({"motif": np.tile(np.arange(1, 7), 20), "tba": np.tile(np.arange(1.0, 7.0), 20),
                      "mouse": np.repeat(["a", "b"], 60)})
    e = effort_classes(b)
    assert e["effort"].tolist() == ["low", "low", "medium", "medium", "high", "high"]
    assert e.attrs["rank_rho_min"] == pytest.approx(1.0)


def test_time_checks_remove_a_pure_age_trend():
    """Motif 1 rises 0.005 per week whatever the arena: raw contrasts are positive, adjusted ones vanish."""
    weeks = dict(zip(ARENAS, (0, 2, 4, 6, 8), strict=True))
    occ, start = {}, {}
    for r, t0 in (("r1", 0), ("r2", 13)):
        for m in range(8):
            for a in ARENAS:
                w = t0 + weeks[a] + (6 if r == "r2" and m < 3 and a == "3d_high" else 0)
                x = 0.1 + 0.005 * w
                occ[r, f"m{m}", a] = pd.Series({1: x, 2: 1 - x})
                start[r, f"m{m}", a] = pd.Timestamp("2025-01-01") + pd.Timedelta(weeks=w)
    names = ["round", "mouse", "arena"]
    o, s = pd.DataFrame(occ).T, pd.Series(start)
    o.index.names = s.index.names = names
    cls = pd.DataFrame({"terrain": ["volumetric", "planar"], "effort": ["high", "low"]}, index=[1, 2])
    r = time_checks(o, cls, s)["volumetric"]
    assert r["same_mice_unadjusted"]["terrain"]["mean"] > 0.02
    assert r["adjusted"]["terrain"]["mean"] == pytest.approx(0.0, abs=1e-9)
    assert r["adjusted"]["graded"]["mean"] == pytest.approx(0.0, abs=1e-9)
    assert r["graded_short_gap"]["n"] == 5
