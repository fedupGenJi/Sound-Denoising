"""Build a blinded listening test (ITU-T P.808-style absolute category rating) as a folder you can zip and share.

    python -m scripts.make_listening_test --out listening_test
    python -m scripts.make_listening_test --out listening_test --page-only   # rebuild the page, keep the clips

Each item is one clip in several versions (noisy, v1, v2 and, where it exists, the clean reference). Every
stimulus gets a random file name, all are normalised to the same loudness, and the page plays them in a
different random order for each rater (fixed per browser; answers are kept in the browser as they go). Raters
score each stimulus on two 1-5 scales (overall quality, background noise intrusiveness) and download their
answers as a CSV. The page explains why the test exists, what the CSV contains and how it is used.
key.csv maps file names to system/condition: do not share it. Analyse with scripts/analyze_listening.py.

--page-only rewrites index.html and HOW_TO.txt from the existing key.csv, so the stimuli and the key stay
the same and no model has to run.
"""
from __future__ import annotations

import argparse
import csv
import json
import secrets
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_DBFS = -26.0

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Listening test: how clean does this speech sound?</title>
<style>
 :root{--bg:#f4f6f8;--card:#fff;--ink:#191919;--muted:#5b636e;--line:#dde2e8;--accent:#257de0;--accent-ink:#fff;
   --soft:#eaf2fc;--done:#00a389;--done-soft:#e3f5f1;--warn:#b5560b}
 @media (prefers-color-scheme:dark){:root{--bg:#15171b;--card:#1e2228;--ink:#e8eaed;--muted:#a3abb6;--line:#333a43;
   --accent:#5aa2f0;--accent-ink:#0d1117;--soft:#1d2a3a;--done:#2fc4a5;--done-soft:#173029;--warn:#f0a35a}}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,"Segoe UI",Roboto,sans-serif}
 .top{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line)}
 .top-in{max-width:820px;margin:0 auto;padding:.6rem 1rem;display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
 .top b{font-size:.95rem} .bar{flex:1;min-width:140px;height:8px;background:var(--line);border-radius:99px;overflow:hidden}
 .bar span{display:block;height:100%;width:0;background:var(--done);transition:width .25s}
 #count{font-size:.9rem;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
 main{max-width:820px;margin:0 auto;padding:1rem}
 .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1.2rem 1.3rem;margin:0 0 1rem}
 h1{font-size:1.55rem;line-height:1.25;margin:.2rem 0 .6rem} h2{font-size:1.05rem;margin:0 0 .4rem}
 .lead{font-size:1.05rem;color:var(--muted);margin:0 0 1rem}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.8rem}
 .box{background:var(--soft);border-radius:10px;padding:.85rem 1rem}
 .box h2{font-size:.98rem} .box p,.box ul{margin:.2rem 0;font-size:.93rem} .box ul{padding-left:1.1rem}
 details{margin-top:.8rem} summary{cursor:pointer;font-weight:600}
 details ul{font-size:.93rem;padding-left:1.2rem;margin:.4rem 0}
 .steps{counter-reset:s;list-style:none;padding:0;margin:.3rem 0 0}
 .steps li{counter-increment:s;position:relative;padding-left:2.1rem;margin:.45rem 0}
 .steps li::before{content:counter(s);position:absolute;left:0;top:.05rem;width:1.5rem;height:1.5rem;border-radius:50%;
   background:var(--accent);color:var(--accent-ink);font-size:.85rem;font-weight:700;display:grid;place-items:center}
 label.name{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;font-weight:600}
 input[type=text]{font:inherit;padding:.5rem .7rem;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);min-width:220px}
 .legend{display:grid;grid-template-columns:auto 1fr;gap:.2rem .8rem;font-size:.9rem;margin-top:.8rem}
 .legend dt{font-weight:600} .legend dd{margin:0;color:var(--muted)}
 .clip{transition:border-color .2s,background .2s} .clip.done{border-color:var(--done);background:linear-gradient(var(--done-soft),var(--card) 3.2rem)}
 .clip-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:.5rem}
 .clip-head strong{font-size:1rem} .chip{font-size:.8rem;padding:.15rem .6rem;border-radius:99px;background:var(--line);color:var(--muted)}
 .clip.done .chip{background:var(--done);color:#fff}
 audio{width:100%;margin:.2rem 0 .6rem}
 fieldset{border:0;padding:0;margin:.55rem 0 0} legend{font-weight:600;font-size:.95rem;margin-bottom:.3rem}
 .scale{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.4rem}
 @media (max-width:480px){main{padding:.6rem}.card{padding:1rem .8rem}.scale{gap:.25rem}.scale label{padding:.4rem .1rem}.scale .w{font-size:.64rem}}
 .scale label{position:relative;display:flex;flex-direction:column;align-items:center;justify-content:flex-start;gap:.1rem;
   padding:.45rem .25rem;border:1px solid var(--line);border-radius:9px;cursor:pointer;text-align:center;min-height:3.6rem;
   transition:background .15s,border-color .15s}
 .scale label:hover{border-color:var(--accent)}
 .scale input{position:absolute;opacity:0;pointer-events:none}
 .scale .n{font-weight:700;font-size:1.05rem;line-height:1.2} .scale .w{font-size:.72rem;line-height:1.2;color:var(--muted);overflow-wrap:anywhere;hyphens:auto}
 .scale input:checked+.n{color:var(--accent-ink)} .scale label:has(input:checked){background:var(--accent);border-color:var(--accent)}
 .scale label:has(input:checked) .w{color:var(--accent-ink)}
 .scale label:has(input:focus-visible){outline:2px solid var(--accent);outline-offset:2px}
 button{font:inherit;font-weight:600;padding:.6rem 1.2rem;border-radius:9px;border:1px solid var(--accent);background:var(--accent);color:var(--accent-ink);cursor:pointer}
 button.ghost{background:transparent;color:var(--accent);padding:.35rem .8rem;font-size:.88rem}
 .finish{text-align:center} .finish p{margin:.4rem 0}
 #status{display:block;margin-top:.6rem;font-weight:600} #status.warn{color:var(--warn)}
 .muted{color:var(--muted);font-size:.9rem}
</style></head><body>
<div class="top"><div class="top-in">
 <b>Listening test</b><div class="bar" aria-hidden="true"><span id="bar"></span></div>
 <span id="count" aria-live="polite"></span><button class="ghost" id="next" type="button">Next unrated &darr;</button>
</div></div>
<main>
<section class="card">
 <h1>How clean does this speech sound?</h1>
 <p class="lead">Thank you for helping with our university project on removing background noise from speech recordings.
 You will hear short clips of English speech and rate each one. It takes about 15&ndash;20 minutes.</p>
 <div class="grid">
  <div class="box"><h2>Why we are asking</h2>
   <p>We built two noise-removal models. Computer scores already say the newer one is better, especially on sudden noises
   like knocks or barks, but those scores only estimate what people hear. Your ratings tell us whether real listeners agree.</p></div>
  <div class="box"><h2>What you will hear</h2>
   <p>The same sentences in different versions: the noisy original, cleaned by either model, and sometimes the clean
   studio recording. Clips are shuffled and unlabelled, so you won't know which is which. That is on purpose.</p></div>
  <div class="box"><h2>What we collect</h2>
   <p>Only what you type and click: your initials or a nickname, a random clip code, the position you heard it in, and your two
   scores. No audio, email, device or location data. Nothing is sent anywhere: you send us the file yourself.</p></div>
 </div>
 <details><summary>How we use your answers</summary>
  <ul>
   <li>We average everyone's scores for each version (a <em>mean opinion score</em>) and compare the two models with a standard
   statistical test, to see whether one sounds better and by how much.</li>
   <li>As a quality check, we confirm that each listener rated the clean recordings above the noisy ones. Answers that fail
   this check are left out, as the ITU-T P.808 standard recommends.</li>
   <li>Results are reported only as group averages in our project report and paper. Your initials just keep the files apart;
   no individual answers are published. Ask the person who sent you this test if you want your answers removed.</li>
  </ul>
 </details>
</section>

<section class="card">
 <h2>Before you start</h2>
 <ol class="steps">
  <li>Use headphones in a quiet place. Play the first clip and set a comfortable volume, then leave it unchanged.</li>
  <li>Listen to each clip to the end, then pick one score on each scale. There are no right answers: rate what you hear, and use the whole scale.</li>
  <li>Your answers are saved in this browser as you go, so you can take a break and come back. <span id="keepnote"></span></li>
  <li>At the end, press <b>Download my answers</b> and send the file back.</li>
 </ol>
 <p style="margin-top:1rem"><label class="name">Your initials or a nickname <input type="text" id="rater" autocomplete="off" maxlength="40"></label></p>
 <dl class="legend">
  <dt>Overall quality</dt><dd>How good does the speech sound overall? 1 Bad &middot; 2 Poor &middot; 3 Fair &middot; 4 Good &middot; 5 Excellent</dd>
  <dt>Background noise</dt><dd>How much does the background noise bother you? 1 Very intrusive &rarr; 5 Not noticeable</dd>
 </dl>
</section>

<form id="f"></form>

<section class="card finish">
 <h2>All done?</h2>
 <p class="muted">Please check that every clip shows <b>Rated</b> (the bar at the top turns full).</p>
 <p><button id="save" type="button">Download my answers</button></p>
 <span id="status" role="status"></span>
 <p class="muted">Send the downloaded <b>ratings_&hellip;.csv</b> file back to the person who shared this test. Thank you!</p>
</section>
</main>
<script>
const STIMULI = __STIMULI__;
const KEY='lt_' + __TEST_ID__;
const OVRL=['Bad','Poor','Fair','Good','Excellent'];
const BAK=['Very intrusive','Somewhat intrusive','Noticeable, not intrusive','Slightly noticeable','Not noticeable'];
// answers survive reloads where the browser allows storage; otherwise the page still works, without that
const store=(()=>{try{const t='__t';localStorage.setItem(t,t);localStorage.removeItem(t);return localStorage}catch(e){return null}})();
const state=store?JSON.parse(store.getItem(KEY)||'{}'):{};
state.answers=state.answers||{};
if(!state.seed){state.seed=Math.random().toString(36).slice(2)}
function persist(){if(store)store.setItem(KEY,JSON.stringify(state))}
function rng(seed){let s=0;for(const c of seed)s=(s*31+c.charCodeAt(0))>>>0;return()=>{s=(s*1664525+1013904223)>>>0;return s/4294967296}}
const order=[...STIMULI];const r=rng(state.seed);
for(let i=order.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
const rated=id=>state.answers[id+'_ovrl']&&state.answers[id+'_bak'];
const done=()=>STIMULI.filter(rated).length;
function progress(){const n=done();document.getElementById('count').textContent=`${n} of ${STIMULI.length} rated`;
  document.getElementById('bar').style.width=(100*n/STIMULI.length)+'%';
  order.forEach(id=>{const c=document.getElementById('c_'+id);c.classList.toggle('done',!!rated(id));
    c.querySelector('.chip').textContent=rated(id)?'Rated':'Not rated'})}
const f=document.getElementById('f');
order.forEach((id,k)=>{const d=document.createElement('section');d.className='card clip';d.id='c_'+id;
  const scale=(q,lab,words)=>`<fieldset><legend>${lab}</legend><div class="scale">`+[1,2,3,4,5].map(v=>
    `<label title="${v}: ${words[v-1]}"><input type="radio" name="${id}_${q}" value="${v}"${state.answers[id+'_'+q]==v?' checked':''}><span class="n">${v}</span><span class="w">${words[v-1]}</span></label>`).join('')+'</div></fieldset>';
  d.innerHTML=`<div class="clip-head"><strong>Clip ${k+1} of ${order.length}</strong><span class="chip">Not rated</span></div>`+
    `<audio controls preload="none" src="stimuli/${id}.wav"></audio>`+scale('ovrl','Overall quality',OVRL)+scale('bak','Background noise',BAK);
  f.appendChild(d)});
// only one clip plays at a time
document.addEventListener('play',e=>{document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);
f.addEventListener('change',e=>{if(e.target.type==='radio'){state.answers[e.target.name]=e.target.value;persist();progress()}});
document.getElementById('next').addEventListener('click',()=>{const id=order.find(i=>!rated(i));
  const t=id?document.getElementById('c_'+id):document.querySelector('.finish');t.scrollIntoView({behavior:'smooth',block:'center'})});
const rater=document.getElementById('rater');rater.value=state.rater||'';
rater.addEventListener('input',()=>{state.rater=rater.value.trim();persist()});
if(!store)document.getElementById('keepnote').textContent='(This browser does not allow saving progress here: please finish in one sitting and do not reload.)';
persist();progress();
document.getElementById('save').addEventListener('click',()=>{
  const name=rater.value.trim();const st=document.getElementById('status');st.className='';
  if(!name){st.textContent='Please enter your initials or a nickname first (under "Before you start").';st.className='warn';rater.focus();return}
  const rows=['rater,stimulus,position,ovrl,bak'];
  STIMULI.forEach(id=>rows.push([name.replace(/,/g,' '),id,order.indexOf(id)+1,state.answers[id+'_ovrl']||'',state.answers[id+'_bak']||''].join(',')));
  const blob=new Blob([rows.join('\\n')],{type:'text/csv'});const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=`ratings_${name.replace(/[^a-z0-9]/gi,'_')}.csv`;a.click();
  const missing=STIMULI.length-done();
  if(missing){st.textContent=`Saved, but ${missing} clips are not fully rated. Use "Next unrated" at the top, then download again.`;st.className='warn'}
  else st.textContent='Saved. Please send the downloaded file back. Thank you!';
});
</script></body></html>
"""

HOW_TO = """LISTENING TEST: HOW TO TAKE PART
================================

Thank you for helping! This takes about 15-20 minutes.

1. Unzip this folder first (Windows: right-click > Extract All; Mac: double-click).
   The test does not work from inside the zip.
2. Open index.html in Chrome, Edge or Firefox (double-click it).
   A laptop or desktop works best.
3. Use headphones in a quiet place. Set the volume on the first clip, then keep it.
4. Rate every clip on two scales (overall quality, background noise).
   Your answers are saved in the browser, so you can pause and come back.
5. Press "Download my answers" at the bottom and send the ratings_<name>.csv
   file back to the person who shared this test.

WHAT WE COLLECT: only your initials or nickname, a random clip code, the order you
heard it in, and your two scores. No audio, email, device or location data. Nothing
is uploaded: you send the file yourself.

HOW WE USE IT: we average everyone's scores for each version of the speech and
compare our two noise-removal models. Results are reported only as group averages
in our university project report and paper. Ask us if you want your answers removed.
"""


def write_page(out: Path, stim: list[str]) -> None:
    page = PAGE.replace("__STIMULI__", json.dumps(stim)).replace("__TEST_ID__", json.dumps(secrets.token_hex(3)))
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "HOW_TO.txt").write_text(HOW_TO, encoding="utf-8", newline="\r\n")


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
    p.add_argument("--page-only", action="store_true", help="rewrite index.html and HOW_TO.txt from the existing key.csv")
    a = p.parse_args()

    if a.page_only:
        with (a.out / "key.csv").open(newline="") as fh:
            stim = [row["stimulus"] for row in csv.DictReader(fh)]
        missing = [s for s in stim if not (a.out / "stimuli" / f"{s}.wav").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} stimuli listed in key.csv are missing from {a.out / 'stimuli'}")
        write_page(a.out, stim)
        print(f"rewrote {a.out / 'index.html'} and HOW_TO.txt for {len(stim)} existing stimuli")
        return

    from scripts.compare_testaudio import load16
    from src.dataset import build_eval_set, load_ids
    from src.enhance import load_enhancer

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
    write_page(a.out, stim)
    with (a.out / "key.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(f"{len(items)} items, {len(stim)} stimuli in {a.out}. Share index.html, HOW_TO.txt and stimuli/ (not key.csv).")


if __name__ == "__main__":
    main()
