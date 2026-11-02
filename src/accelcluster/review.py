"""Blind human review of clusters: per-cluster video clips + a static rating page.

For each cluster, sample bouts (runs of consecutive same-label windows within a part):
``n_proto`` bouts closest to the exemplar and ``n_random`` random bouts, spread across parts.
Clips are cut from ``gh_trackcrop`` with ``pad`` frames of context; in-cluster frames get a
coloured border so the rater knows which span to judge.

Negative control: ``n_decoys`` fake clusters, each made of random bouts from *different* real
clusters, are shuffled in among the real ones under anonymous ids. Raters who call decoys
"coherent" are giving uncalibrated ratings. ``key.json`` (kept out of the page) maps ids to truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pandas as pd

FPS = 30
BORDER = 6


@dataclass
class Bout:
    cluster: int
    part_id: str
    w0: int  # first window (global index)
    w1: int  # last window (inclusive)
    frame_start: int
    frame_end: int


def find_bouts(labels: np.ndarray, meta: pd.DataFrame, max_gap_s: float = 0.02) -> list[Bout]:
    part = meta["part_id"].to_numpy()
    ts, te = meta["t_start"].to_numpy(), meta["t_end"].to_numpy()
    contiguous = np.zeros(len(labels), dtype=bool)
    contiguous[1:] = (labels[1:] == labels[:-1]) & (part[1:] == part[:-1]) & (ts[1:] - te[:-1] < max_gap_s)
    starts = np.flatnonzero(~contiguous)
    ends = np.r_[starts[1:] - 1, len(labels) - 1]
    fs, fe = meta["frame_start"].to_numpy(), meta["frame_end"].to_numpy()
    return [Bout(int(labels[a]), str(part[a]), int(a), int(b), int(fs[a]), int(fe[b])) for a, b in zip(starts, ends,
                                                                                                         strict=True)]


def choose_bouts(bouts: list[Bout], d_exemplar: np.ndarray, n_proto: int, n_random: int,
                 rng: np.random.Generator) -> dict[int, list[Bout]]:
    by_cluster: dict[int, list[Bout]] = {}
    for b in bouts:
        by_cluster.setdefault(b.cluster, []).append(b)
    chosen = {}
    for k, bs in by_cluster.items():
        score = np.array([d_exemplar[b.w0 : b.w1 + 1].min() for b in bs])
        proto = [bs[i] for i in np.argsort(score)[:n_proto]]
        rest = [b for b in bs if b not in proto]
        by_part: dict[str, list[Bout]] = {}
        for i in rng.permutation(len(rest)):
            by_part.setdefault(rest[i].part_id, []).append(rest[i])
        queues = [by_part[p] for p in rng.permutation(sorted(by_part))]
        picked: list[Bout] = []
        while len(picked) < n_random and any(queues):  # round-robin over parts so picks span recordings
            for q in queues:
                if q and len(picked) < n_random:
                    picked.append(q.pop())
        chosen[k] = proto + picked
    return chosen


def cut_clips(video: Path, clips: list[tuple[str, int, int, int, int]]) -> None:
    """clips: (out_path, clip_start, clip_end, hi_start, hi_end) in source frames, end exclusive."""
    clips = sorted(clips, key=lambda c: c[1])
    with av.open(str(video)) as ic:
        vs = ic.streams.video[0]
        tb = vs.time_base
        if tb is None:
            raise RuntimeError(f"{video}: no time base")
        for out_path, c0, c1, h0, h1 in clips:
            ic.seek(int(Fraction(max(c0, 0), FPS) / tb), stream=vs, backward=True)
            with av.open(out_path, "w") as oc:
                os_ = oc.add_stream("libx264", rate=FPS)
                os_.width, os_.height, os_.pix_fmt = vs.codec_context.width, vs.codec_context.height, "yuv420p"
                os_.options = {"crf": "20", "preset": "veryfast", "movflags": "+faststart"}
                for frame in ic.decode(vs):
                    if frame.pts is None:
                        continue
                    i = round(float(frame.pts * tb) * FPS)
                    if i < c0:
                        continue
                    if i >= c1:
                        break
                    img = frame.to_ndarray(format="rgb24")
                    if h0 <= i < h1:
                        for edge in (np.s_[:BORDER], np.s_[-BORDER:], np.s_[:, :BORDER], np.s_[:, -BORDER:]):
                            img[edge] = (255, 140, 0)
                    for pkt in os_.encode(av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")):
                        oc.mux(pkt)
                for pkt in os_.encode():
                    oc.mux(pkt)


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Cluster review — {{name}}</title>
<style>body{font:15px system-ui;margin:12px;background:#fafafa}section{background:#fff;margin:0 0 18px;padding:10px;
border:1px solid #ddd;border-radius:8px}.grid{display:flex;flex-wrap:wrap;gap:6px}video{width:160px;height:160px;
background:#000}label{display:inline-block;margin:6px 12px 6px 0}textarea{width:100%;box-sizing:border-box}
#out{height:8em;font:12px monospace}button{font-size:15px;padding:6px 12px}</style></head><body>
<h1>Cluster review — {{name}}</h1>
<p>Each block is one candidate behaviour. The orange border marks the frames that belong to it; the rest is context.
Judge whether the bordered spans show <b>one consistent behaviour</b>. Ratings are kept in this browser.
When done, press <b>Copy ratings</b> and paste them back to Claude.</p>
<p>Rater: <input id=rater> <button id=copy>Copy ratings</button> <span id=msg></span></p>
<textarea id=out readonly placeholder="ratings CSV appears here"></textarea>
{{sections}}
<script>
const KEY='review-{{name}}';let st={};
try{st=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}}
document.querySelectorAll('section').forEach(s=>{const id=s.dataset.id;const r=st[id]||{};
 s.querySelectorAll('input[type=radio]').forEach(i=>{i.checked=(r.rating===i.value);i.onchange=()=>{
  st[id]={...st[id],rating:i.value};save()}});
 const t=s.querySelector('textarea');t.value=r.note||'';t.oninput=()=>{st[id]={...st[id],note:t.value};save()}});
function csv(){const rater=document.getElementById('rater').value||'anon';let c='rater,block,rating,note\\n';
 document.querySelectorAll('section').forEach(s=>{const r=st[s.dataset.id]||{};
  c+=[rater,s.dataset.id,r.rating||'',JSON.stringify(r.note||'')].join(',')+'\\n'});return c}
document.getElementById('copy').onclick=async()=>{const c=csv();const o=document.getElementById('out');o.value=c;
 const m=document.getElementById('msg');try{await navigator.clipboard.writeText(c);m.textContent='copied'}
 catch(e){o.select();m.textContent='select the text below and copy it'}};
</script></body></html>"""


def build_review(out_dir: Path, labels: np.ndarray, exemplars: np.ndarray, T: np.ndarray, meta: pd.DataFrame,
                 trackcrop: dict[str, Path], *, n_proto: int = 3, n_random: int = 5, n_decoys: int = 3,
                 pad: int = 15, seed: int = 0, name: str = "review") -> dict:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clips").mkdir(exist_ok=True)
    d_ex = np.abs(T - T[exemplars[labels - 1]]).sum(axis=1)
    bouts = find_bouts(labels, meta)
    chosen = choose_bouts(bouts, d_ex, n_proto, n_random, rng)
    blocks: dict[str, dict] = {}
    for k, bs in chosen.items():
        blocks[f"c{k}"] = {"truth": "cluster", "cluster": k, "bouts": bs}
    real = list(chosen)
    per_block = n_proto + n_random
    for j in range(n_decoys):
        ks = rng.choice(real, size=min(per_block, len(real)), replace=False)
        blocks[f"d{j}"] = {"truth": "decoy", "cluster": None,
                           "bouts": [chosen[int(k)][rng.integers(len(chosen[int(k)]))] for k in ks]}
    anon = rng.permutation(len(blocks))
    key, jobs = {}, {}
    sections = []
    for blk, a in zip(blocks.values(), anon, strict=True):
        aid = f"B{a + 1:03d}"
        key[aid] = {"truth": blk["truth"], "cluster": blk["cluster"], "clips": []}
        vids = []
        for i, b in enumerate(blk["bouts"]):
            fn = f"clips/{aid}_{i}.mp4"
            key[aid]["clips"].append({"part": b.part_id, "frames": [b.frame_start, b.frame_end],
                                      "windows": [b.w0, b.w1]})
            jobs.setdefault(b.part_id, []).append((str(out_dir / fn), b.frame_start - pad, b.frame_end + pad,
                                                   b.frame_start, b.frame_end))
            vids.append(f'<video src="{fn}" autoplay loop muted playsinline></video>')
        radios = "".join(f'<label><input type=radio name={aid} value={v}> {v}</label>'
                         for v in ("coherent", "mixed", "not-coherent", "cannot-tell"))
        sections.append((a, f'<section data-id={aid}><h3>{aid}</h3><div class=grid>{"".join(vids)}</div>'
                            f'<p>{radios}</p><textarea placeholder="behaviour name / notes"></textarea></section>'))
    for part, clips in jobs.items():
        cut_clips(trackcrop[part], clips)
    html = PAGE.replace("{{name}}", name).replace("{{sections}}", "\n".join(s for _, s in sorted(sections)))
    (out_dir / "index.html").write_text(html)
    (out_dir / "key.json").write_text(json.dumps(key, indent=1))
    return {"blocks": len(blocks), "clusters": len(chosen), "decoys": n_decoys,
            "clips": sum(len(v) for v in jobs.values())}


def score_ratings(key_path: Path, ratings_csv: Path) -> dict:
    """Coherent rate for real clusters vs decoys (decoy rate = rater false-positive rate)."""
    key = json.loads(key_path.read_text())
    r = pd.read_csv(ratings_csv)
    r["truth"] = r["block"].map(lambda b: key[b]["truth"])
    r = r[r["rating"].notna() & (r["rating"] != "cannot-tell")]
    rate = r.groupby("truth")["rating"].apply(lambda s: float((s == "coherent").mean())).to_dict()
    return {"coherent_rate": rate, "n_rated": int(len(r))}
