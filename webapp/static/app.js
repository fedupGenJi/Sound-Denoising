"use strict";
const $ = (id) => document.getElementById(id);
const body = document.body;
const AUDIO = { original: $("a-original"), clean: $("a-clean") };
let limits = { public: false, minutes: 30, megabytes: 2048, keepMinutes: 180 };
const START = $("title").textContent;
let job = null, upload = null, timer = 0, run = 0, playing = "clean", seeking = false;

// ---- the voice print
const ramp = (stops) => Array.from({ length: 256 }, (_, v) => {
  const x = v / 255 * (stops.length - 1), i = Math.min(Math.floor(x), stops.length - 2);
  return stops[i].map((c, k) => c + (stops[i + 1][k] - c) * (x - i));
});
const GLOW = ramp([[24, 10, 44], [58, 24, 92], [128, 38, 120], [226, 84, 92], [255, 158, 104], [255, 240, 214]]);
const COOL = ramp([[24, 10, 44], [38, 40, 100], [56, 92, 164], [96, 160, 214], [170, 214, 240]]);
const bytes = (hex) => Uint8Array.from({ length: hex.length / 2 }, (_, i) => parseInt(hex.slice(2 * i, 2 * i + 2), 16));
/* colour(at) gives the colour of one point; points run bottom to top, column after column */
function paint(canvas, p, colour) {
  canvas.width = p.cols; canvas.height = p.rows;
  const g = canvas.getContext("2d"), img = g.createImageData(p.cols, p.rows);
  for (let c = 0; c < p.cols; c++) for (let r = 0; r < p.rows; r++) {
    const i = ((p.rows - 1 - r) * p.cols + c) * 4, rgb = colour(c * p.rows + r);
    for (let k = 0; k < 3; k++) img.data[i + k] = rgb[k];
    img.data[i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
}
const wipe = (share) => $("print").style.setProperty("--wipe", `${(share * 100).toFixed(1)}%`);
function showPrint(p) {
  const [noisy, clean] = p.layers.map(bytes);
  paint($("noisy"), p, (i) => GLOW[noisy[i]]); paint($("cleaned"), p, (i) => GLOW[clean[i]]);
}
function showSteps(p) {
  const [noisy, clean] = p.layers.map(bytes);
  // voice where the network kept the sound, noise where it took more than about 8 dB away
  const colour = { noisy: (i) => GLOW[noisy[i]], clean: (i) => GLOW[clean[i]], split: (i) => (noisy[i] - clean[i] > 33 ? COOL : GLOW)[noisy[i]] };
  for (const c of document.querySelectorAll("canvas[data-step]")) paint(c, p, colour[c.dataset.step]);
}
let example = null;
async function showExample() {
  try { example ??= await (await fetch("/example.json")).json(); } catch { return; }
  if (body.dataset.state !== "done") showPrint(example);
}

// ---- states
function setState(state) { body.dataset.state = state; $("seek").hidden = $("head").hidden = state !== "done"; }
function reset(state = "empty", error = "") {
  run++; clearTimeout(timer); upload?.abort(); upload = null; pause();
  if (job) fetch(`/jobs/${job.id}`, { method: "DELETE", keepalive: true }).catch(() => {});
  job = null;
  for (const a of Object.values(AUDIO)) { a.removeAttribute("src"); a.load(); }
  $("picture").hidden = true; $("picture").removeAttribute("src"); $("picture").load();
  $("file").value = ""; $("error").textContent = error;
  $("title").textContent = START; $("compare").value = 50;
  document.title = "Voice cleaner";
  setState(state); wipe(.5); showExample();
}
function working(text, share = null, shown = share) {
  $("status").textContent = text; $("percent").textContent = shown === null ? "" : `${Math.round(100 * shown)}%`;
  wipe(1 - (share ?? 0));
}

// ---- upload and progress
function add(file) {
  if (!file) return;
  if (file.size === 0) return reset("failed", "This file is empty. Choose another one.");
  if (file.size > limits.megabytes * 1024 ** 2) return reset("failed", `This file is too large. The limit is ${limits.megabytes} MB.`);
  reset("working");
  const mine = run;
  $("title").textContent = file.name;
  working("Adding the file");
  const x = upload = new XMLHttpRequest();
  x.open("POST", "/jobs");
  x.setRequestHeader("X-File-Name", encodeURIComponent(file.name));
  x.upload.onprogress = (e) => { if (mine === run) working("Adding the file", 0, e.loaded / e.total); };
  x.onerror = () => { if (mine === run) reset("failed", "The file could not be added. Check that the app is still running, then try again."); };
  x.onload = () => {
    if (mine !== run) return;
    upload = null;
    let r = {}; try { r = JSON.parse(x.responseText); } catch { /* handled below */ }
    if (x.status !== 201) return reset("failed", r.error || "The file could not be added. Try again.");
    job = r; follow(mine);
  };
  x.send(file);
}
async function follow(mine, misses = 0) {
  let r = null;
  try { const a = await fetch(`/jobs/${job.id}`); r = await a.json(); if (!a.ok) r = { state: "failed", error: r.error }; } catch { misses++; }
  if (mine !== run) return;
  if (misses > 8) return reset("failed", "The app stopped answering. Start it again, then add the file once more.");
  if (r) {
    misses = 0;
    if (r.state === "failed") return reset("failed", r.error);
    if (r.state === "done") { job = r; return done(); }
    if (r.state === "waiting") working(r.ahead > 1 ? `Waiting: ${r.ahead} files are before yours` : "Waiting for one other file to finish");
    else working("Cleaning", r.progress);
  }
  timer = setTimeout(follow, 350, mine, misses);
}

// ---- result
function done() {
  const r = job.result;
  for (const [k, a] of Object.entries(AUDIO)) a.src = `/jobs/${job.id}/${k}`;
  if (r.video) $("picture").src = `/jobs/${job.id}/source`;
  $("length").textContent = clock(r.duration);
  $("seek").setAttribute("aria-valuemax", Math.round(r.duration));
  document.querySelector("input[value=clean]").checked = true;
  $("result").textContent = r.quieter >= 3 ? `Gaps between words are ${r.quieter} dB quieter` : "";
  const at = `/jobs/${job.id}/download/`;
  const [main, other] = r.video ? [["video", "Download video"], ["wav", "Download sound only (WAV)"]] : [["wav", "Download WAV"], ["mp3", "Download MP3"]];
  $("saveMain").href = at + main[0]; $("saveMain").textContent = main[1];
  $("saveOther").href = at + other[0]; $("saveOther").textContent = other[1];
  showPrint(r.print);
  document.title = `${job.name} is clean`;
  setState("done"); wipe(1); choose(); place(0);
  $("title").focus({ preventScroll: true });
}
function choose() {
  if (!job?.result) return;
  const version = document.querySelector("input[name=version]:checked").value;
  $("print").offsetWidth;  // reading the width makes the wipe start from the old position
  wipe(version === "original" ? 1 : 0);
  swap(version);
}

// ---- playing: one version sounds at a time, all share one position
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
function swap(next) {
  if (next === playing) return;
  const from = AUDIO[playing], to = AUDIO[next], on = !from.paused, t = from.currentTime;
  playing = next; to.currentTime = t; from.pause();
  if (on) to.play().catch(() => {});
}
function pause() { for (const a of Object.values(AUDIO)) a.pause(); $("picture").pause(); }
function toggle() {
  const a = AUDIO[playing];
  if (!a.paused) return pause();
  if (a.ended || a.currentTime >= job.result.duration - .05) goTo(0);
  a.play().catch(() => {});
}
function goTo(t) {
  t = Math.min(Math.max(t, 0), job.result.duration);
  AUDIO[playing].currentTime = t;
  if (job.result.video) $("picture").currentTime = t;
  place(t);
}
function place(t) {
  $("head").style.left = `${100 * t / job.result.duration}%`;
  $("now").textContent = clock(t);
  $("seek").setAttribute("aria-valuenow", Math.round(t));
  $("seek").setAttribute("aria-valuetext", `${clock(t)} of ${clock(job.result.duration)}`);
}
function tick() {
  const a = AUDIO[playing], p = $("picture");
  if (job?.result && !a.paused) {
    place(a.currentTime);
    if (job.result.video && !p.hidden && !p.seeking) {
      if (Math.abs(p.currentTime - a.currentTime) > .12) p.currentTime = a.currentTime;
      if (p.paused && !p.ended) p.play().catch(() => {});
    }
  }
  if (!Object.values(AUDIO).every((x) => x.paused)) requestAnimationFrame(tick);
}
for (const a of Object.values(AUDIO)) {
  a.onplay = () => { $("play").textContent = "Pause"; tick(); };
  a.onpause = () => { if (AUDIO[playing].paused) { $("play").textContent = "Play"; $("picture").pause(); } };
}
$("picture").onloadedmetadata = () => { $("picture").hidden = !$("picture").videoWidth; };
$("picture").onerror = () => { $("picture").hidden = true; };  // a format this browser can't show; sound and download still work

// ---- input
$("compare").oninput = () => { $("print").classList.add("held"); wipe($("compare").value / 100); };
$("compare").onchange = () => $("print").classList.remove("held");
$("file").onchange = () => add($("file").files[0]);
$("cancel").onclick = () => reset();
$("again").onclick = () => { reset(); $("title").focus({ preventScroll: true }); scrollTo(0, 0); };
$("play").onclick = toggle;
document.querySelectorAll("input[name=version]").forEach((i) => { i.onchange = choose; });
const seek = $("seek"), toTime = (e) => (e.clientX - seek.getBoundingClientRect().left) / seek.clientWidth * job.result.duration;
seek.onpointerdown = (e) => { seeking = true; seek.setPointerCapture(e.pointerId); goTo(toTime(e)); };
seek.onpointermove = (e) => { if (seeking) goTo(toTime(e)); };
seek.onpointerup = seek.onpointercancel = () => { seeking = false; };
seek.onkeydown = (e) => {
  const t = AUDIO[playing].currentTime, d = job.result.duration;
  const to = { ArrowRight: t + 2, ArrowUp: t + 2, ArrowLeft: t - 2, ArrowDown: t - 2, PageUp: t + 10, PageDown: t - 10, Home: 0, End: d }[e.key];
  if (to !== undefined) { e.preventDefault(); goTo(to); } else if (e.key === " " || e.key === "Enter") { e.preventDefault(); toggle(); }
};
let depth = 0;
const hasFile = (e) => e.dataTransfer?.types.includes("Files"), free = () => ["empty", "failed", "done"].includes(body.dataset.state);
addEventListener("dragenter", (e) => { if (hasFile(e) && free()) { depth++; body.classList.add("dragging"); } });
addEventListener("dragleave", () => { if (depth && --depth === 0) body.classList.remove("dragging"); });
addEventListener("dragover", (e) => { if (hasFile(e)) e.preventDefault(); });
addEventListener("drop", (e) => { if (!hasFile(e)) return; e.preventDefault(); depth = 0; body.classList.remove("dragging"); if (free()) add(e.dataTransfer.files[0]); });
async function showLimits() {
  try { limits = await (await fetch("/limits.json")).json(); } catch { /* the defaults above are fine */ }
  const size = limits.megabytes >= 1024 ? `${limits.megabytes / 1024} GB` : `${limits.megabytes} MB`;
  $("limits").textContent = `Files up to ${limits.minutes} minutes and ${size}. ` + (limits.public
    ? `Your file is only used to clean it, and is deleted when you start over or after ${limits.keepMinutes} minutes without use.`
    : "The file stays on this computer.");
}
showLimits();
showExample().then(() => {  // the one opening move: the haze clears from the right up to the middle
  if (!example) return;
  showSteps(example);
  if (body.dataset.state !== "empty") return;
  $("print").classList.add("opening-move"); $("print").offsetWidth; wipe(.5);
  setTimeout(() => $("print").classList.remove("opening-move"), 1600);
});
