"""Build a blinded listening test (ITU-T P.808-style absolute category rating) as a folder you can zip and share.

    python -m scripts.make_listening_test --out listening_test

Each item is one clip in several versions (noisy, v1, v2 and, where it exists, the clean reference). Every
stimulus gets a random file name, all are normalised to the same loudness, and the page plays them in a
different random order for each rater (fixed per browser; answers are kept in the browser as they go). Raters score each stimulus on two 1-5 scales (overall quality,
background noise intrusiveness) and download their answers as a CSV. key.csv maps file names to
system/condition: do not share it. Analyse with scripts/analyze_listening.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import secrets
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.compare_testaudio import load16
from src.dataset import build_eval_set, load_ids
from src.enhance import load_enhancer

TARGET_DBFS = -26.0

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Listening test</title>
<style>
 body{font:16px/1.5 system-ui,Segoe UI,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#191919}
 h1{font-size:1.5rem} .item{border:1px solid #d8dde3;border-radius:8px;padding:1rem;margin:1rem 0}
 fieldset{border:0;padding:0;margin:.5rem 0} legend{font-weight:600}
 label{margin-right:1rem;white-space:nowrap} audio{width:100%} .muted{color:#5b636e;font-size:.9rem}
 button{font:inherit;padding:.6rem 1.2rem;border-radius:6px;border:1px solid #2f5d8c;background:#2f5d8c;color:#fff;cursor:pointer}
 #status{margin-left:1rem}
</style></head><body>
<h1>Listening test: speech with background noise</h1>
<p>Please use headphones in a quiet room and set a comfortable volume on the first clip, then keep it fixed.
Listen to each clip fully. There are no right answers; rate what you hear.</p>
<p><label>Your name or initials: <input id="rater" autocomplete="off"></label></p>
<p class="muted">Overall quality: 1 Bad, 2 Poor, 3 Fair, 4 Good, 5 Excellent.<br>
Background noise: 1 Very intrusive, 2 Somewhat intrusive, 3 Noticeable but not intrusive, 4 Slightly noticeable, 5 Not noticeable.<br>
<span id="keepnote">Your answers are kept in this browser as you go, so you can take a break or reload the page.</span></p>
<p id="progress" class="muted"></p>
<form id="f"></form>
<p><button id="save" type="button">Download my answers</button><span id="status" role="status"></span></p>
<script>
const STIMULI = __STIMULI__;
const KEY='lt_' + __TEST_ID__;
// answers survive reloads where the browser allows storage; otherwise the page still works, without that
const store=(()=>{try{const t='__t';localStorage.setItem(t,t);localStorage.removeItem(t);return localStorage}catch(e){return null}})();
const state=store?JSON.parse(store.getItem(KEY)||'{}'):{};
state.answers=state.answers||{};
if(!state.seed){state.seed=Math.random().toString(36).slice(2)}
function persist(){if(store)store.setItem(KEY,JSON.stringify(state))}
function rng(seed){let s=0;for(const c of seed)s=(s*31+c.charCodeAt(0))>>>0;return()=>{s=(s*1664525+1013904223)>>>0;return s/4294967296}}
const order=[...STIMULI];const r=rng(state.seed);
for(let i=order.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
const done=()=>STIMULI.filter(id=>state.answers[id+'_ovrl']&&state.answers[id+'_bak']).length;
function progress(){document.getElementById('progress').textContent=`${done()} of ${STIMULI.length} clips rated`}
const f=document.getElementById('f');
order.forEach((id,k)=>{const d=document.createElement('div');d.className='item';
  const scale=(q,lab)=>`<fieldset><legend>${lab}</legend>`+[1,2,3,4,5].map(v=>`<label><input type="radio" name="${id}_${q}" value="${v}"${state.answers[id+'_'+q]==v?' checked':''}> ${v}</label>`).join('')+'</fieldset>';
  d.innerHTML=`<p><strong>Clip ${k+1} of ${order.length}</strong></p><audio controls preload="none" src="stimuli/${id}.wav"></audio>`+scale('ovrl','Overall quality')+scale('bak','Background noise');
  f.appendChild(d)});
f.addEventListener('change',e=>{if(e.target.type==='radio'){state.answers[e.target.name]=e.target.value;persist();progress()}});
const rater=document.getElementById('rater');rater.value=state.rater||'';
rater.addEventListener('input',()=>{state.rater=rater.value.trim();persist()});
if(!store)document.getElementById('keepnote').textContent='This browser does not allow saving progress: please finish in one sitting and do not reload the page.';
persist();progress();
document.getElementById('save').addEventListener('click',()=>{
  const name=rater.value.trim();const st=document.getElementById('status');
  if(!name){st.textContent='Please enter your name or initials first.';rater.focus();return}
  const rows=['rater,stimulus,position,ovrl,bak'];
  STIMULI.forEach(id=>rows.push([name.replace(/,/g,' '),id,order.indexOf(id)+1,state.answers[id+'_ovrl']||'',state.answers[id+'_bak']||''].join(',')));
  const blob=new Blob([rows.join('\\n')],{type:'text/csv'});const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=`ratings_${name.replace(/[^a-z0-9]/gi,'_')}.csv`;a.click();
  const missing=STIMULI.length-done();
  st.textContent=missing?`Saved, but ${missing} clips are not fully rated.`:'Saved. Please send the downloaded file back.';
});
</script></body></html>
"""


def normalise(x: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-9
    y = x * (10 ** (TARGET_DBFS / 20) / rms)
    peak = np.max(np.abs(y))
    return (y * (0.99 / peak) if peak > 0.99 else y).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", default=None, help="name=checkpoint (default v1 and v2)")
    p.add_argument("--n-burst", type=int, default=6, help="test clips with burst noise at 0 dB")
    p.add_argument("--n-esc50", type=int, default=4, help="test clips with ESC-50 sudden sounds at 0 dB")
    p.add_argument("--n-original", type=int, default=4, help="original VoiceBank-DEMAND noisy test clips")
    p.add_argument("--real", nargs="*", default=["testaudio/const_noise.wav", "testaudio/nonconst_noise.wav"],
                   help="real recordings (no clean reference); cut to --real-seconds from --real-start")
    p.add_argument("--real-start", type=float, default=11.0)
    p.add_argument("--real-seconds", type=float, default=8.0)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/test_ids.txt"))
    p.add_argument("--clean-dir", type=Path, default=Path("data_16k/test/clean"))
    p.add_argument("--noisy-dir", type=Path, default=Path("data_16k/test/noisy"))
    p.add_argument("--esc50-dir", type=Path, default=Path("data_16k/esc50_test"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, default=Path("listening_test"))
    a = p.parse_args()

    models = dict(s.split("=", 1) for s in (a.model or ["v1=checkpoints/best.pt", "v2=checkpoints_v2/best.pt"]))
    enh = {k: load_enhancer(v, name=k) for k, v in models.items()}
    rng = np.random.default_rng(a.seed)
    ids = load_ids(a.manifest)
    # clips of 2.5-6 s are long enough to judge and short enough to keep the test under ~25 minutes
    pick = [u for u in rng.permutation(ids)]
    items = []
    used = set()

    def take(cond_items, n, cond):
        for it in cond_items:
            if len([i for i in items if i["cond"] == cond]) >= n:
                break
            if it["utt_id"] in used or not 2.5 <= len(it["clean"]) / 16000 <= 6:
                continue
            used.add(it["utt_id"])
            items.append({"cond": cond, "utt": it["utt_id"], "clean": it["clean"], "noisy": it["noisy"]})

    pool = [u for u in pick[:200]]
    take(build_eval_set(pool, a.clean_dir, a.noisy_dir, "burst", 0.0, seed=2026), a.n_burst, "burst@0dB")
    take(build_eval_set(pool, a.clean_dir, a.noisy_dir, "original"), a.n_original, "original")
    if a.n_esc50 and (a.esc50_dir / "manifest.csv").exists():
        rows = [r for r in csv.DictReader((a.esc50_dir / "manifest.csv").open()) if float(r["snr"]) == 0.0]
        rows = [rows[i] for i in rng.permutation(len(rows))]
        esc = [{"utt_id": r["utt_id"], "clean": sf.read(a.esc50_dir / r["clean"], dtype="float32")[0],
                "noisy": sf.read(a.esc50_dir / r["noisy"], dtype="float32")[0]} for r in rows[:80]]
        take(esc, a.n_esc50, "esc50@0dB")
    for path in a.real:
        x = load16(Path(path)).astype(np.float32)
        s = int(a.real_start * 16000)
        items.append({"cond": "real", "utt": Path(path).stem, "clean": None,
                      "noisy": x[s: s + int(a.real_seconds * 16000)]})

    (a.out / "stimuli").mkdir(parents=True, exist_ok=True)
    key, stim = [], []
    for it in items:
        versions = {"noisy": it["noisy"], **{k: e(it["noisy"]) for k, e in enh.items()}}
        if it["clean"] is not None:
            versions["clean"] = it["clean"]
        for system, y in versions.items():
            sid = secrets.token_hex(4)
            sf.write(a.out / "stimuli" / f"{sid}.wav", normalise(y), 16000, subtype="PCM_16")
            key.append({"stimulus": sid, "system": system, "condition": it["cond"], "item": it["utt"]})
            stim.append(sid)
    page = PAGE.replace("__STIMULI__", json.dumps(stim)).replace("__TEST_ID__", json.dumps(secrets.token_hex(3)))
    (a.out / "index.html").write_text(page, encoding="utf-8")
    with (a.out / "key.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(f"{len(items)} items, {len(stim)} stimuli in {a.out}. Share index.html + stimuli/ (not key.csv).")


if __name__ == "__main__":
    main()
