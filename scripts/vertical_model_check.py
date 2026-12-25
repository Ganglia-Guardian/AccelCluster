"""What do the windows in the models' "vertical" states look like? (genotype-blind; aggregates over all animals)

    python scripts/vertical_model_check.py --cohort <dir>... --sessions sessions.csv --labels A-s2=<analysis dir> ...

3D arena high tier, minutes 0-30 of included sessions. Per model: share of windows in vertical states; of those, the
share that move mostly vertically (own power share > 1/2) or more than isotropic (> 1/3), against the same shares in
all other moving windows (lift); how many of the mostly-vertical windows the model finds (recall); median dynamic RMS
board uprightness (−ĝ_x), and levelled pitch beyond 45° up or down (``vertical.body_pitch``),
inside and outside the states; and how much of the vertical states' summed power comes from their top
10% of windows (the states are labelled by summed power, so a few vigorous windows can decide).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from mitopark_sets import session_windows
from vertical_measure import levels

from accelcluster.vertical import PITCH_DEG, body_pitch, window_flags


def load(mdir: str, sessions: list[dict], labels: dict[str, str]) -> pd.DataFrame:
    root = Path(mdir)
    key = ["part_id", "window"]
    w = session_windows(root).merge(pd.read_parquet(root / "kinematics.parquet"), on=key)
    w = w.merge(pd.read_parquet(root / "windows.parquet", columns=[*key, "centroid_speed"]), on=key)
    w["body_pitch"] = body_pitch(w, levels(w, sessions)[0])
    recs = [s["recording"] for s in sessions if s["arena"] == "3d_high"]
    w = w[w["recording"].isin(recs) & (w["tis"] < 1800)]
    for n, d in labels.items():
        lab = pd.read_parquet(Path(d) / "labels" / f"{root.name}.parquet", columns=["part_id", "t_start", "vertical"])
        w = w.merge(lab.rename(columns={"vertical": n}), on=["part_id", "t_start"], how="left", validate="1:1")
    return w[["pitch", "body_pitch", "av2", "ah2", *labels]].assign(sess=w["recording"].to_numpy())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", type=Path, nargs="+", required=True)
    ap.add_argument("--sessions", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    s = pd.read_csv(a.sessions, keep_default_na=False)
    s = s[s["included"].astype(str) == "True"]
    labels = dict(x.split("=", 1) for x in a.labels)
    jobs = [(str(c / m), g[["recording", "week", "arena"]].to_dict("records")) for m, g in s.groupby("mouse")
            for c in a.cohort if (c / m).exists()]
    with ProcessPoolExecutor(13) as ex:
        w = pd.concat(ex.map(load, [j[0] for j in jobs], [j[1] for j in jobs], [labels] * len(jobs)))
    tot = (w["av2"] + w["ah2"]).to_numpy()
    share, rms = w["av2"].to_numpy() / tot, np.sqrt(tot)
    moving, vert = window_flags(w)
    pitch, elev = w["pitch"].to_numpy(), w["body_pitch"].to_numpy()
    tilt = {"up45": elev > PITCH_DEG, "down45": elev < -PITCH_DEG}
    print("all windows, tilt > 45 deg:", {k: round(float(x.mean()), 4) for k, x in tilt.items()})
    print("levelled pitch (deg) quantiles 1/5/25/50/75/95/99:",
          np.round(np.quantile(elev, [.01, .05, .25, .5, .75, .95, .99])).tolist())
    for k, x in tilt.items():
        print(f"  mostly vertical movement within {k}: {vert[x].mean():.3f}; share of all mostly vertical windows: "
              f"{x[vert].mean():.3f}")
    print(f"{len(w)} windows; moving {moving.mean():.2f}; own share quantiles 5/50/95/99 of moving windows: "
          f"{np.round(np.quantile(share[moving], [.05, .5, .95, .99]), 3).tolist()}")
    rows = []
    for m in labels:
        v = w[m].to_numpy().astype(bool)
        o = ~v & moving
        t = np.sort(tot[v])[::-1]
        rows.append({"model": m, "in_vertical_states": v.mean(), "mostly_vertical": vert[v].mean(),
                     "mostly_vertical_elsewhere": vert[o].mean(), "over_third": (share[v] > 1 / 3).mean(),
                     "over_third_elsewhere": (share[o] > 1 / 3).mean(), "recall": v[vert].mean(),
                     "median_share": np.median(share[v]), "rms_g": np.median(rms[v]), "rms_g_elsewhere":
                     np.median(rms[o]), "pitch": np.median(pitch[v]), "pitch_elsewhere": np.median(pitch[o]),
                     **{k: x[v].mean() for k, x in tilt.items()},
                     **{k + "_recall": v[x].mean() for k, x in tilt.items()},
                     "power_top10pct": t[:max(len(t) // 10, 1)].sum() / t.sum()})
    df = pd.DataFrame(rows).round(3)
    print(df.set_index("model").T.to_string())
    q = pd.DataFrame({"rms": pd.cut(rms, [0, .05, .1, .2, .4, .8, 1.6, 9]), "v": share > .5, "p": pitch})
    print(q.groupby("rms", observed=True).agg(windows=("v", "size"), mostly_vertical=("v", "mean"),
                                              pitch=("p", "median")).round(3).to_string())
    if a.out:
        a.out.write_text(json.dumps(df.to_dict("records"), indent=1))


if __name__ == "__main__":
    main()
