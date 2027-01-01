import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from paper1_climb import classify, climb_rates, enrichment, match_level  # noqa: E402


def track(z: np.ndarray, net: float = 60.0) -> pd.DataFrame:
    n = len(z)
    lo, hi = np.clip(np.arange(n) - 1, 0, n - 1), np.clip(np.arange(n) + 1, 0, n - 1)
    return pd.DataFrame({"part_id": "p", "recording": "r", "arena": "3d_mid", "z": z, "dz": z[hi] - z[lo],
                         "net": net, "path": 90.0, "rec_s": np.arange(n) * 0.3})


def test_climb_needs_a_lasting_step_and_travel():
    z = np.r_[np.zeros(20), np.full(20, 100.0), np.zeros(20)]
    d = classify(track(z))
    assert set(np.flatnonzero(d["cls"] == "up")) <= {19, 20} and (d["cls"] == "up").any()
    assert set(np.flatnonzero(d["cls"] == "down")) <= {39, 40} and (d["cls"] == "down").any()
    assert (d["cls"] == "level").sum() > 30
    assert not classify(track(z, net=10.0))["cls"].isin(["up", "down"]).any()  # a rear in place
    spike = np.zeros(40)
    spike[20] = 100.0  # up and back at once
    assert not classify(track(spike))["cls"].isin(["up", "down"]).any()


def test_unknown_height_is_never_an_event():
    z = np.r_[np.zeros(20), np.full(20, 100.0)]
    z[22] = np.nan
    d = classify(track(z))
    assert not d["cls"].isin(["up", "down"]).any() and not d["known"].iloc[19]


def test_rates_count_a_run_once():
    d = classify(track(np.r_[np.zeros(20), np.full(20, 100.0), np.zeros(20)]))
    r = climb_rates(d).loc["3d_mid"]
    assert np.isclose(r["per_hour"] * d["known"].sum() * 0.3 / 3600, 2)


def test_matching_is_one_to_one_on_path_and_enrichment_finds_the_motif():
    rng = np.random.default_rng(0)
    rows = []
    for m in range(4):
        cls = np.r_[np.repeat("up", 100), np.repeat("level", 800)]
        kin = np.where(rng.random(900) < np.where(cls == "up", 0.6, 0.2), 10, 1)
        rows.append(pd.DataFrame({"mouse": f"m{m}", "recording": f"r{m}", "cls": cls, "kin": kin,
                                  "path": rng.uniform(50, 150, 900)}))
    pairs = pd.concat([match_level(r.assign(row=r.index)).assign(mouse=r["mouse"].iloc[0]) for r in rows])
    a, b = pairs.iloc[::2].reset_index(), pairs.iloc[1::2].reset_index()
    assert (abs(a["path"] / b["path"] - 1) < 0.12).all() and (b["cls"] == "level").all()
    assert not pairs.duplicated(["mouse", "row"]).any()
    e = enrichment(pairs, "up", 10)
    assert len(e) == 4 and (e["log2"] > 0.5).all() and abs(e["log2"].mean() - np.log2(3)) < 0.4
