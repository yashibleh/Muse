import { useEffect, useMemo, useRef, useState } from "react";

/* ══════════════════════════════════════════════════════════════
   MUSE — frontend. Only dependency: react.
   Data layer: swap `analyzeTrack()` for a FastAPI call returning the
   schema in mockAnalysis() (song, trajectory, emotions, features, model…).
   transitions + moments are derived client-side if the API omits them.
   ══════════════════════════════════════════════════════════════ */

const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), lerp = (a, b, u) => a + (b - a) * u, sm = u => u * u * (3 - 2 * u);
const fmt = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const mean = a => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const slope = a => { const n = Math.max(1, Math.floor(a.length / 3)); return mean(a.slice(-n)) - mean(a.slice(0, n)); };
const rnd = s => () => ((s = Math.imul(s ^ (s >>> 15), s | 1)), (s ^= s + Math.imul(s ^ (s >>> 7), s | 61)), ((s ^ (s >>> 14)) >>> 0) / 4294967296);
const hue = v => lerp(212, 32, (v + 1) / 2); // valence: cool blue → warm amber
const col = (v, l = 62, a = 1) => `hsla(${hue(v)},80%,${l}%,${a})`;
const NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

// latent emotional space anchors [valence, arousal] – only used by the MOCK generator
const EMO = { serenity: [.55, -.6], longing: [-.2, -.25], tension: [-.55, .6], awe: [.3, .35], catharsis: [.7, .8], reflection: [.05, -.75], nostalgia: [.25, -.35], melancholy: [-.7, -.55], wonder: [.5, .1], loneliness: [-.5, -.8], triumph: [.8, .55] };
const EMOTIONS = Object.keys(EMO);
const SEG = [["serenity", 0, .18], ["longing", .18, .34], ["tension", .34, .51], ["awe", .51, .64], ["catharsis", .64, .85], ["reflection", .85, 1]];

function mockAnalysis(dur = 214, title = "Untitled Study", artist = "Unknown Artist") {
  const R = rnd(Math.round(dur) * 7 + 3), N = Math.floor(dur / 2), T = [...Array(N)].map((_, i) => i * 2);
  const emotions = SEG.map(([label, a, b]) => ({ start: a * dur, end: b * dur, label, intensity: +(.62 + R() * .33).toFixed(2), confidence: +(.6 + R() * .3).toFixed(2), primary: true }));
  const prim = [...emotions], mids = prim.map(e => (e.start + e.end) / 2);
  emotions.push({ start: .05 * dur, end: .2 * dur, label: "nostalgia", intensity: .42, confidence: .55, primary: false }, { start: .4 * dur, end: .56 * dur, label: "loneliness", intensity: .36, confidence: .5, primary: false }, { start: .66 * dur, end: .84 * dur, label: "triumph", intensity: .55, confidence: .62, primary: false });
  const trajectory = T.map(t => {
    let j = mids.findIndex(m => m > t); if (j < 0) j = mids.length - 1; const k = Math.max(0, j - 1);
    const a0 = EMO[prim[k].label], b0 = EMO[prim[j].label], u = k === j ? 0 : sm(clamp((t - mids[k]) / (mids[j] - mids[k]), 0, 1));
    return { time: t, valence: +(lerp(a0[0], b0[0], u) + Math.sin(t / 7) * .05 + (R() - .5) * .06).toFixed(3), arousal: +(lerp(a0[1], b0[1], u) + Math.sin(t / 5 + 1) * .05 + (R() - .5) * .06).toFixed(3) };
  });
  const A = trajectory.map(p => (p.arousal + 1) / 2), V = trajectory.map(p => (p.valence + 1) / 2), n = () => (R() - .5) * .08;
  const roots = [0, 0, 9, 4, 1, 0], prof = [1, .15, .3, .6, .3, .35, .1, .8, .25, .4, .2, .3];
  return {
    song: { id: "demo", title, artist, duration: dur }, trajectory, emotions,
    features: {
      rms: A.map(a => clamp(.15 + .7 * a + n(), 0, 1)), spectral_centroid: A.map((a, i) => clamp(.2 + .4 * a + .3 * V[i] + n(), 0, 1)),
      onset_strength: A.map((a, i) => clamp(.1 + .75 * a * a + .1 * Math.sin(i / 2) + n(), 0, 1)), zcr: A.map((a, i) => clamp(.15 + .4 * a + .2 * V[i] + n(), 0, 1)),
      tempo: A.map(() => 112 + (R() - .5) * 4),
      mfcc: [...Array(13)].map((_, k) => A.map((a, i) => clamp(.5 + .3 * Math.sin(i / (5 + k)) / (1 + k * .15) + (k % 2 ? a - .5 : V[i] - .5) * .7 + n(), 0, 1))),
      chroma: [...Array(12)].map((_, p) => trajectory.map((pt, i) => { const s = Math.max(0, prim.findIndex(e => pt.time < e.end)); return clamp(prof[(p - roots[s] + 12) % 12] * (.6 + .4 * A[i]) + (R() - .5) * .15, 0, 1); })),
    },
    associations: {
      valence: [["MFCC 1", .70], ["RMS energy", .68], ["Spectral centroid", .47], ["ZCR", .41], ["MFCC 4", -.76], ["MFCC 9", -.73]],
      arousal: [["RMS energy", .84], ["Onset strength", .71], ["Spectral centroid", .52], ["MFCC 2", .39], ["MFCC 6", -.44], ["MFCC 11", -.58]],
    },
    similar_tracks: [["Nocturne in Slow Light", "Ada Verne", .91, 3], ["Harbour Lamps", "Kesi & The Tide", .84, 11], ["Cathedral Static", "Oren Lisle", .78, 19]].map(([t, a, s, seed]) => ({ title: t, artist: a, similarity: s, seed })),
    model: { name: "Muse Emotion Model", version: "0.1", dataset: "DEAM", representation: "18 handcrafted acoustic features", targets: "Arousal + Valence (+ experimental higher-order emotions)", window: "5 seconds", analyzed: new Date().toISOString().slice(0, 10) },
    transitions: [], moments: [],
  };
}

const FK = [["rms", "RMS energy"], ["spectral_centroid", "Spectral centroid"], ["onset_strength", "Onset strength"], ["zcr", "Zero-crossing rate"]];
function withDerived(D) {
  const T = D.trajectory, P = D.emotions.filter(e => e.primary !== false), ix = t => clamp(Math.round(t / 2), 0, T.length - 1);
  const win = (k, a, b) => mean(D.features[k].slice(ix(a), ix(b) + 1));
  const transitions = D.transitions.length ? D.transitions : P.slice(1).map((e, i) => {
    const t = e.start, d = {}; FK.forEach(([k]) => (d[k] = win(k, t, t + 10) - win(k, t - 10, t)));
    const a = T[ix(t - 4)], b = T[ix(t + 4)];
    const harmony = mean(D.features.chroma.map(r => Math.abs(mean(r.slice(ix(t), ix(t + 10) + 1)) - mean(r.slice(ix(t - 10), ix(t) + 1)))));
    return { time: t, from: P[i].label, to: e.label, strength: +clamp(Math.hypot(b.valence - a.valence, b.arousal - a.arousal) / 1.2, 0, 1).toFixed(2), deltas: d, harmony };
  });
  if (D.moments.length) return { ...D, transitions };
  const ar = T.map(p => p.arousal), pk = ar.indexOf(Math.max(...ar)), rms = D.features.rms;
  let sv = 0, svi = 0; T.forEach((p, i) => { if (i > 2) { const d = Math.abs(p.valence - T[i - 3].valence); if (d > sv) { sv = d; svi = i - 1; } } });
  let dr = 0, dri = 0; rms.forEach((x, i) => { if (i > 3) { const d = rms[i - 4] - x; if (d > dr) { dr = d; dri = i - 2; } } });
  const bt = [...transitions].sort((a, b) => b.strength - a.strength)[0];
  const moments = [{ time: T[pk].time, kind: "peak", title: "Arousal peak" }, bt && { time: bt.time, kind: "transition", title: "Major emotional transition" }, { time: T[svi].time, kind: "shift", title: "Valence shift" }, { time: T[dri].time, kind: "drop", title: "Energy decline" }].filter(Boolean).sort((a, b) => a.time - b.time);
  return { ...D, transitions, moments };
}

// ← replace with: const r = await fetch("/api/analyze", { method:"POST", body: formData }); return withDerived(await r.json());
async function analyzeTrack(file, dur) { return withDerived(mockAnalysis(Math.round(clamp(dur, 30, 600)), file ? file.name.replace(/\.[^.]+$/, "") : "Demo Study No. 1", file ? "Uploaded track" : "Muse Sample")); }

/* ══════════════════════ styles ══════════════════════ */
const CSS = `
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,200..500;1,9..144,200..400&family=Instrument+Sans:wght@400;500&family=JetBrains+Mono:wght@400&display=swap');
:root{--bg:#050a16;--s:#0a1120;--ink:#ece6da;--mute:#8993a8;--amb:#f2a65a;--cool:#5fb0d6;--ln:rgba(200,215,255,.1)}
*{box-sizing:border-box;margin:0}
html{scroll-behavior:smooth}
body,#root{background:var(--bg)!important;color:var(--ink);font:400 15px/1.65 'Instrument Sans',sans-serif;min-height:100vh;max-width:none!important;width:100%!important;display:block!important;padding:0!important;text-align:left!important}
button{font:inherit;color:inherit;background:none;border:0;cursor:pointer}
button:focus-visible,canvas:focus-visible{outline:2px solid var(--amb);outline-offset:3px}
.serif{font-family:Fraunces,serif;font-weight:250;letter-spacing:-.02em}
.mono{font:400 11.5px/1.4 'JetBrains Mono',monospace;color:var(--mute);letter-spacing:.02em}
nav{position:fixed;inset:0 0 auto;z-index:50;display:flex;justify-content:space-between;align-items:center;padding:20px 40px;background:linear-gradient(#050a16dd,transparent)}
nav .links{display:flex;gap:28px}nav .links button{color:var(--mute);transition:color .3s}nav .links button:hover,nav .links .on{color:var(--ink)}
.logo{font-size:24px}
.btn{padding:13px 26px;border:1px solid var(--ln);border-radius:99px;transition:.35s}.btn:hover{border-color:var(--amb);color:var(--amb)}
.btn.p{background:var(--ink);color:#08101e;border-color:var(--ink)}.btn.p:hover{background:var(--amb);border-color:var(--amb);color:#08101e}
.blk{max-width:1240px;margin:0 auto;padding:110px 32px 0}
.blk h2{font-size:clamp(30px,4vw,46px);line-height:1.1;margin:6px 0 10px}
.blk .lead{color:var(--mute);max-width:62ch;margin-bottom:26px}
.card{background:linear-gradient(165deg,#0d1526,#080d19);border:1px solid var(--ln);border-radius:10px;padding:18px}
.grid{display:grid;gap:14px}.g3{grid-template-columns:repeat(auto-fit,minmax(230px,1fr))}.g2{grid-template-columns:repeat(auto-fit,minmax(340px,1fr))}
.hero{position:relative;height:100vh;min-height:640px;overflow:hidden;display:flex;align-items:center}
.hero canvas{position:absolute;inset:0;width:100%;height:100%}
.hero:after{content:"";position:absolute;inset:0;background:radial-gradient(ellipse at 20% 40%,#050a16ee 0,#050a1688 38%,transparent 70%),linear-gradient(transparent 70%,var(--bg))}
.hero .in{position:relative;z-index:2;padding:0 6vw;max-width:900px}
.hero h1{font-size:clamp(84px,15vw,190px);line-height:.9;font-weight:200}
.hero h3{font-size:clamp(22px,3vw,34px);font-style:italic;font-weight:200;margin:12px 0 18px;color:#f4d9b5}
.hero p{color:#b9c2d6;max-width:46ch;margin-bottom:34px}.hero .cta{display:flex;gap:14px;flex-wrap:wrap}
.pipe{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:0;border-top:1px solid var(--ln)}
.pipe div{padding:20px 16px 0 0;color:var(--mute);font-size:13px}.pipe b{display:block;color:var(--ink);font-weight:500;font-size:14px;margin-bottom:4px}
.quote{font-size:clamp(28px,4.4vw,56px);line-height:1.12;max-width:20ch}
.drop{border:1px dashed rgba(242,166,90,.4);border-radius:14px;padding:70px 20px;text-align:center;transition:.3s;background:radial-gradient(ellipse at 50% 120%,#f2a65a14,transparent 60%)}.drop.h{border-color:var(--amb);background:#f2a65a12}
.bars{display:flex;gap:3px;align-items:center;height:90px}.bars i{flex:1;border-radius:2px;background:#2a3348;transform-origin:center;animation:bar 1.3s ease-in-out infinite;height:100%;transition:background .4s}.bars i.l{background:var(--amb)}
@keyframes bar{0%,100%{transform:scaleY(.15)}50%{transform:scaleY(1)}}
.stages{display:grid;gap:6px;margin-top:22px}.stages div{color:#4c566c;transition:.4s}.stages .d{color:var(--mute)}.stages .a{color:var(--amb)}
.player{display:flex;gap:18px;align-items:center}.pbtn{width:54px;height:54px;border-radius:50%;background:var(--ink);color:#08101e;display:grid;place-items:center;flex:none;transition:.3s}.pbtn:hover{background:var(--amb)}
.wave{width:100%;height:80px;cursor:pointer}
.mapwrap{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:14px}@media(max-width:980px){.mapwrap{grid-template-columns:1fr}}
.map{position:relative;border:1px solid var(--ln);border-radius:12px;overflow:hidden;height:min(72vh,640px);min-height:440px;background:#050a16}
.map canvas{width:100%;height:100%;display:block;cursor:crosshair;touch-action:none}
.hud{position:absolute;pointer-events:none;font-size:13px}.hud.tl{left:18px;top:14px}.hud.tr{right:14px;top:14px;display:flex;gap:6px;pointer-events:auto;flex-wrap:wrap;justify-content:flex-end}.hud.bl{left:16px;bottom:12px;max-width:60%}
.chip{padding:5px 12px;border:1px solid var(--ln);border-radius:99px;font-size:12.5px;color:var(--mute);background:#050a16aa;transition:.25s;white-space:nowrap}.chip:hover{color:var(--ink)}.chip.on{border-color:var(--amb);color:var(--amb)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
.panel{min-height:440px;display:flex;flex-direction:column;gap:12px}.panel h3{font-size:44px;line-height:1;text-transform:capitalize}
.kv{display:flex;justify-content:space-between;border-bottom:1px solid var(--ln);padding:5px 0;font-size:13.5px}.kv span{color:var(--mute)}
.ev{display:flex;align-items:center;gap:10px;font-size:12.5px;color:var(--mute)}.ev span{width:118px;flex:none}.ev i{position:relative;flex:1;height:3px;background:var(--ln)}.ev u{position:absolute;top:0;height:100%;display:block}.ev b{width:14px;color:var(--ink);font-weight:400}
.tl{position:relative;cursor:crosshair}.tl svg{width:100%;display:block}
.draw{stroke-dasharray:1;stroke-dashoffset:1;animation:draw 2.4s .2s ease forwards}@keyframes draw{to{stroke-dashoffset:0}}
.tip{position:absolute;top:0;transform:translateX(-50%);background:#0b1324ee;border:1px solid var(--ln);border-radius:8px;padding:8px 12px;font-size:12.5px;pointer-events:none;white-space:nowrap;z-index:5}
.mom{display:flex;gap:16px;align-items:baseline;width:100%;text-align:left;padding:14px 0;border-bottom:1px solid var(--ln);transition:.3s}.mom:hover{padding-left:10px;color:var(--amb)}.mom .serif{font-size:26px;min-width:64px}
.heat{position:relative;display:grid;grid-template-columns:64px 1fr}.heat canvas{width:100%;display:block;border-radius:6px;animation:rev 1.8s ease both;cursor:pointer}.heat .lab{display:flex;flex-direction:column;justify-content:space-around;font-size:11px}
@keyframes rev{from{clip-path:inset(0 100% 0 0)}to{clip-path:inset(0 0 0 0)}}
.ph{position:absolute;top:0;bottom:0;width:1px;background:var(--amb);pointer-events:none;box-shadow:0 0 8px var(--amb)}
.sec{text-align:left;transition:.3s}.sec.on{border-color:var(--amb)}.sec:hover{transform:translateY(-3px)}
.bar2{display:flex;align-items:center;gap:10px;font-size:13px;margin:7px 0}.bar2 span{width:132px;flex:none;color:var(--mute)}.bar2 i{flex:1;height:5px;position:relative;background:var(--ln);border-radius:3px}.bar2 u{display:block;position:absolute;height:100%;border-radius:3px}.bar2 b{width:46px;font-weight:400;text-align:right}
.soon{border-style:dashed;background:repeating-linear-gradient(135deg,transparent 0 10px,#ffffff05 10px 11px)}
.badge{display:inline-block;padding:2px 10px;border:1px solid var(--amb);color:var(--amb);border-radius:99px;font-size:12px}
dl{display:grid;grid-template-columns:auto 1fr;gap:8px 28px}dt{color:var(--mute)}
footer{max-width:1240px;margin:0 auto;padding:90px 32px 60px;color:var(--mute);font-size:13px;max-width:80ch}
@media(prefers-reduced-motion:reduce){*{animation-duration:.01s!important;scroll-behavior:auto!important}}
`;

/* ══════════════════════ audio transport ══════════════════════ */
function useTransport(D, src) {
  const el = useRef(null), tr = useRef({ t: 0, playing: false }), [ui, setUi] = useState({ t: 0, playing: false }), last = useRef(0);
  useEffect(() => {
    let id, lu = 0;
    const tick = n => {
      const s = tr.current, dt = (n - last.current) / 1000; last.current = n;
      if (src && el.current) s.t = el.current.currentTime;
      else if (s.playing) { s.t += dt; if (s.t >= D.song.duration) { s.t = D.song.duration; s.playing = false; } }
      if (n - lu > 66) { lu = n; setUi(u => (u.t === s.t && u.playing === s.playing ? u : { t: s.t, playing: s.playing })); }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick); return () => cancelAnimationFrame(id);
  }, [D, src]);
  const seek = t => { t = clamp(t, 0, D.song.duration); tr.current.t = t; if (src && el.current) el.current.currentTime = t; setUi(u => ({ ...u, t })); };
  const play = p => { tr.current.playing = p; if (src && el.current) p ? el.current.play().catch(() => {}) : el.current.pause(); setUi(u => ({ ...u, playing: p })); };
  return { el, tr, ui, seek, play };
}

/* ══════════════════════ landing hero ══════════════════════ */
function Hero() {
  const r = useRef();
  useEffect(() => {
    const c = r.current, x = c.getContext("2d"); let id, w, h, dpr;
    const rs = () => { dpr = devicePixelRatio || 1; w = c.clientWidth; h = c.clientHeight; c.width = w * dpr; c.height = h * dpr; }; rs(); addEventListener("resize", rs);
    const R = rnd(42), P = [...Array(1100)].map(() => ({ u: R(), v: R() - .5, s: .3 + R(), k: R() }));
    const ridge = (u, t) => h * (.66 - .1 * Math.sin(u * 4.2 + t * .25) - .06 * Math.sin(u * 9 - t * .4) - .1 * u);
    const draw = ms => {
      const t = ms / 1000; x.setTransform(dpr, 0, 0, dpr, 0, 0);
      const g = x.createLinearGradient(0, 0, 0, h); g.addColorStop(0, "#0b2a6b"); g.addColorStop(.6, "#0a1c48"); g.addColorStop(1, "#050a16"); x.fillStyle = g; x.fillRect(0, 0, w, h);
      x.globalCompositeOperation = "lighter";
      P.forEach(p => {
        p.u = (p.u + p.s * .00035) % 1; const X = p.u * w, band = 40 + 170 * Math.abs(Math.sin(p.u * 3 + t * .1)), Y = ridge(p.u, t) + p.v * band * (.4 + p.k), dy = ridge(p.u + .004, t) - ridge(p.u, t);
        const warm = p.k > .45; x.strokeStyle = warm ? `hsla(${22 + p.k * 30},95%,${58 + p.k * 20}%,${.15 + .4 * p.s * .5})` : `hsla(${190 + p.k * 30},80%,62%,${.1 + .25 * p.s * .5})`;
        x.lineWidth = .6 + p.s * .9; x.beginPath(); x.moveTo(X, Y); x.lineTo(X - 14 * p.s - 6, Y - dy * 3.5 - 1); x.stroke();
      });
      x.lineWidth = 1.2; [0, 1, 2].forEach(k => { x.beginPath(); for (let i = 0; i <= 200; i++) { const u = i / 200, y = ridge(u, t) + Math.sin(u * 60 + t * 2 + k) * 6 * Math.sin(u * 3.14); i ? x.lineTo(u * w, y + k * 7) : x.moveTo(0, y); } x.strokeStyle = `rgba(255,214,170,${.35 - k * .1})`; x.stroke(); });
      x.globalCompositeOperation = "source-over"; id = requestAnimationFrame(draw);
    };
    id = requestAnimationFrame(draw); return () => { cancelAnimationFrame(id); removeEventListener("resize", rs); };
  }, []);
  return <canvas ref={r} aria-hidden="true" />;
}

/* ══════════════════════ upload / analysis pipeline ══════════════════════ */
const STAGES = ["Uploading", "Decoding audio", "Extracting acoustic features", "Building audio representation", "Analyzing emotional trajectory", "Detecting transitions", "Generating interpretation"];
function Uploader({ onDone }) {
  const [info, setInfo] = useState(null), [p, setP] = useState(0), [hov, setHov] = useState(false), [err, setErr] = useState(""), inp = useRef();
  const run = (file, dur) => {
    setInfo({ name: file ? file.name : "demo_study.wav", fmt: (file ? file.name.split(".").pop() : "wav").toUpperCase(), dur });
    const url = file ? URL.createObjectURL(file) : null; let v = 0;
    const id = setInterval(async () => { v += 1; setP(v); if (v >= 100) { clearInterval(id); const D = await analyzeTrack(file, dur); setTimeout(() => onDone(D, url), 350); } }, 55);
  };
  const start = file => {
    if (!file) return run(null, 214);
    if (!/\.(mp3|wav|flac|ogg)$/i.test(file.name)) return setErr("Unsupported format. Use MP3, WAV, FLAC or OGG.");
    setErr(""); const a = new Audio(URL.createObjectURL(file)); const go = () => run(file, isFinite(a.duration) ? a.duration : 200);
    a.onloadedmetadata = go; a.onerror = go;
  };
  const stage = Math.min(STAGES.length - 1, Math.floor(p / (100 / STAGES.length)));
  return (
    <section className="blk" style={{ paddingTop: 140, minHeight: "100vh" }}>
      <div className="mono">Analysis instrument</div><h2 className="serif">Bring a track to Muse</h2>
      <p className="lead">Muse listens to the audio itself, not the lyrics, and maps how its predicted emotional state moves through time.</p>
      {!info ? (
        <div className={"drop" + (hov ? " h" : "")} onDragOver={e => { e.preventDefault(); setHov(true); }} onDragLeave={() => setHov(false)} onDrop={e => { e.preventDefault(); setHov(false); start(e.dataTransfer.files[0]); }}>
          <div className="serif" style={{ fontSize: 30, marginBottom: 6 }}>Drop an audio file here</div>
          <div className="mono" style={{ marginBottom: 24 }}>MP3 · WAV · FLAC · OGG</div>
          <input ref={inp} type="file" accept=".mp3,.wav,.flac,.ogg,audio/*" hidden onChange={e => start(e.target.files[0])} />
          <div style={{ display: "flex", gap: 12, justifyContent: "center", flexWrap: "wrap" }}><button className="btn p" onClick={() => inp.current.click()}>Choose a file</button><button className="btn" onClick={() => start(null)}>Use the demo track</button></div>
          {err && <p style={{ color: "#ff9a7a", marginTop: 16 }} role="alert">{err}</p>}
        </div>
      ) : (
        <div className="card">
          <div style={{ display: "flex", gap: 28, flexWrap: "wrap", marginBottom: 20 }}>
            {[["File", info.name], ["Format", info.fmt], ["Duration", fmt(info.dur)], [p < 14 ? "Upload" : "Analysis", `${Math.min(100, Math.round(p))}%`]].map(([k, v]) => <div key={k}><div className="mono">{k}</div><div>{v}</div></div>)}
          </div>
          <div className="bars" aria-hidden="true">{[...Array(72)].map((_, i) => <i key={i} className={i / 72 * 100 < p ? "l" : ""} style={{ animationDelay: `${i * 45}ms`, animationDuration: `${1 + (i % 7) * .18}s` }} />)}</div>
          <div className="stages">{STAGES.map((s, i) => <div key={s} className={i < stage ? "d" : i === stage ? "a" : ""}>{i < stage ? "✓ " : i === stage ? "◌ " : "· "}{s}</div>)}</div>
        </div>
      )}
    </section>
  );
}

/* ══════════════════════ waveform + player ══════════════════════ */
function Wave({ D, ui, seek }) {
  const bars = useMemo(() => { const R = rnd(9), n = 140; return [...Array(n)].map((_, i) => .12 + .88 * D.features.rms[Math.round(i / n * (D.features.rms.length - 1))] * (.6 + R() * .4)); }, [D]);
  const n = bars.length, pos = ui.t / D.song.duration * n;
  return (
    <svg className="wave" viewBox={`0 0 ${n * 6} 80`} preserveAspectRatio="none" role="slider" aria-label="Seek" aria-valuenow={Math.round(ui.t)} onClick={e => { const r = e.currentTarget.getBoundingClientRect(); seek((e.clientX - r.left) / r.width * D.song.duration); }}>
      {bars.map((b, i) => { const near = Math.exp(-(((i - pos) / 3) ** 2)), h = b * 70 * (1 + (ui.playing ? .35 * near : 0)); return <rect key={i} x={i * 6} width="3.2" y={40 - h / 2} height={h} rx="1.6" fill={i < pos ? "var(--amb)" : "#5b6577"} opacity={i < pos ? .95 : .5} />; })}
    </svg>
  );
}

/* ══════════════════════ THE EMOTIONAL MAP ══════════════════════
   Space: valence → x, arousal → y. Every visual is bound to model output:
   region size = intensity · softness/contour clarity = confidence · contour turbulence = arousal volatility ·
   particle density = intensity · particle scatter = uncertainty · particle speed = arousal · hue = valence.  */
const evRegion = (D, e) => { const i0 = Math.round(e.start / 2), i1 = Math.round(e.end / 2) + 1; return FK.map(([k, l]) => ({ l, d: mean(D.features[k].slice(i0, i1)) - mean(D.features[k]) })); };

function EmotionalMap({ D, tr, seek, play, sel, setSel, layers, filter, journey }) {
  const ref = useRef(), cam = useRef({ x: 0, y: 0, z: 1, tz: 1, follow: true }), st = useRef({}), drag = useRef(null), jr = useRef(journey); jr.current = journey;
  const G = useMemo(() => {
    const T = D.trajectory, prims = D.emotions.filter(e => e.primary !== false), pe = t => prims.find(e => t <= e.end) || prims[prims.length - 1];
    const pts = T.map(p => ({ t: p.time, x: p.valence * 400, y: -p.arousal * 280, v: p.valence, a: p.arousal, c: pe(p.time).confidence }));
    const regions = D.emotions.map((e, k) => {
      const s = pts.filter(p => p.t >= e.start && p.t <= e.end), sp = s.length ? s : [pts[0]], ar = sp.map(p => p.a);
      return { ...e, k, x: mean(sp.map(p => p.x)), y: mean(sp.map(p => p.y)), v: mean(sp.map(p => p.v)), a: mean(ar), r: 55 + e.intensity * 95, turb: ar.length > 2 ? mean(ar.slice(1).map((v, i) => Math.abs(v - ar[i]))) : .05 };
    });
    const R = rnd(5), w = pts.map(p => pe(p.t).intensity), tot = w.reduce((a, b) => a + b, 0);
    const parts = [...Array(480)].map(() => { let r = R() * tot, i = 0; while (r > w[i] && i < w.length - 1) { r -= w[i]; i++; } const p = pts[i]; return { t0: p.t, ph: R() * 6.28, sp: .3 + (p.a + 1) * .5, s: .8 + R() * 1.4, o: .4 + R() * 1.2, c: p.c, turb: Math.abs((pts[i + 1] || p).a - p.a), ls: D.emotions.filter(e => p.t >= e.start && p.t <= e.end).map(e => e.label) }; });
    const at = t => { const f = clamp(t / 2, 0, pts.length - 1), i = Math.floor(f), j = Math.min(i + 1, pts.length - 1), u = f - i, A = pts[i], B = pts[j]; return { x: lerp(A.x, B.x, u), y: lerp(A.y, B.y, u), v: lerp(A.v, B.v, u), a: lerp(A.a, B.a, u) }; };
    return { pts, regions, parts, at, prims };
  }, [D]);

  useEffect(() => {
    const c = ref.current, x = c.getContext("2d"); let id, w = 0, h = 0, dpr = 1;
    const rs = () => { dpr = devicePixelRatio || 1; w = c.clientWidth; h = c.clientHeight; c.width = w * dpr; c.height = h * dpr; }; rs(); const ro = new ResizeObserver(rs); ro.observe(c);
    const draw = ms => {
      const cm = cam.current, t = tr.current.t, P = G.at(t), time = ms / 1000, k = w / 1000, dur = D.song.duration;
      if (jr.current) { cm.follow = true; cm.tz = 1.7; }
      if (cm.follow) { cm.x += (P.x * .6 - cm.x) * .06; cm.y += (P.y * .6 - cm.y) * .06; }
      cm.z += (cm.tz - cm.z) * .08;
      const S = (X, Y) => [w / 2 + (X - cm.x) * cm.z * k, h / 2 + (Y - cm.y) * cm.z * k]; st.current = { S, k, cm };
      x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, w, h);
      const bg = x.createRadialGradient(w / 2, h * .4, 0, w / 2, h / 2, w * .75); bg.addColorStop(0, "#0e1a33"); bg.addColorStop(1, "#04070e"); x.fillStyle = bg; x.fillRect(0, 0, w, h);
      // axes: the metaphor legend
      const [ox, oy] = S(0, 0); x.strokeStyle = "rgba(200,215,255,.07)"; x.lineWidth = 1; x.beginPath(); x.moveTo(0, oy); x.lineTo(w, oy); x.moveTo(ox, 0); x.lineTo(ox, h); x.stroke();
      x.font = "10.5px 'JetBrains Mono'"; x.fillStyle = "rgba(160,175,205,.4)"; x.textAlign = "left"; x.fillText("valence −", 16, clamp(oy, 20, h - 8) - 6); x.textAlign = "right"; x.fillText("valence +", w - 16, clamp(oy, 20, h - 8) - 6); x.textAlign = "center"; x.fillText("arousal +", clamp(ox, 50, w - 50), 42); x.fillText("arousal −", clamp(ox, 50, w - 50), h - 12);

      // L1 landscape: territories + contours
      G.regions.forEach(r => {
        const on = t >= r.start && t <= r.end, dim = filter && filter !== r.label, [sx, sy] = S(r.x, r.y), Rr = r.r * cm.z * k;
        const al = (dim ? .15 : 1) * (on ? 1.5 : .72) * (.35 + r.intensity * .6) * (filter === r.label ? 1.4 : 1);
        if (layers.has(1)) {
          const g = x.createRadialGradient(sx, sy, 0, sx, sy, Rr * 1.5); g.addColorStop(0, col(r.v, 58, .5 * al)); g.addColorStop(clamp(r.confidence * .5, .2, .55), col(r.v, 50, .16 * al)); g.addColorStop(1, col(r.v, 40, 0));
          x.fillStyle = g; x.beginPath(); x.arc(sx, sy, Rr * 1.5, 0, 7); x.fill();
          for (let q = 1; q <= 4; q++) {
            x.beginPath();
            for (let s = 0; s <= 56; s++) { const th = s / 56 * 6.2832, wob = 1 + r.turb * 2.4 * Math.sin(th * (3 + q) + time * .6 * (1 + r.turb * 6) + q) + .04 * Math.sin(th * 2 + r.k), rr = Rr * (.3 + q * .24) * wob, px = sx + Math.cos(th) * rr, py = sy + Math.sin(th) * rr; s ? x.lineTo(px, py) : x.moveTo(px, py); }
            x.closePath(); x.strokeStyle = col(r.v, 72, (.24 - q * .035) * al * (.35 + r.confidence * .65)); x.lineWidth = .8; x.stroke();
          }
          if (filter === r.label) { x.beginPath(); x.arc(sx, sy, Rr * (1.25 + .05 * Math.sin(time * 3)), 0, 7); x.strokeStyle = col(r.v, 75, .5); x.stroke(); }
        }
        if (layers.has(2) || on) { x.font = `${on ? 500 : 400} ${on ? 13 : 11}px 'Instrument Sans'`; x.textAlign = "center"; x.letterSpacing = "2px"; x.fillStyle = `rgba(236,230,218,${dim ? .2 : on ? 1 : .6})`; x.fillText(r.label, sx, sy + (r.primary === false ? 18 : 4)); x.letterSpacing = "0px"; }
      });

      // particles: density ∝ intensity, scatter ∝ uncertainty, speed ∝ arousal
      G.parts.forEach(p => {
        const dim = filter && !p.ls.includes(filter), tt = clamp(p.t0 + Math.sin(time * p.sp + p.ph) * 6, 0, dur), q = G.at(tt), sp = (6 + (1 - p.c) * 34 + p.turb * 60) * p.o;
        const [a, b] = S(q.x + Math.cos(p.ph * 3 + time * .3 * p.sp) * sp, q.y + Math.sin(p.ph * 2 + time * .25 * p.sp) * sp), near = Math.exp(-(((tt - t) / 14) ** 2));
        x.fillStyle = col(q.v, 74, (.1 + .7 * near) * (dim ? .2 : 1)); const s = p.s * Math.sqrt(cm.z); x.fillRect(a, b, s, s);
      });

      // L3 journey path
      if (layers.has(3)) {
        x.lineCap = "round"; x.beginPath(); G.pts.forEach((p, i) => { const [a, b] = S(p.x, p.y); i ? x.lineTo(a, b) : x.moveTo(a, b); }); x.strokeStyle = "rgba(236,230,218,.12)"; x.lineWidth = 1; x.stroke();
        const ci = Math.min(Math.floor(t / 2), G.pts.length - 1);
        for (let i = 1; i <= ci; i++) { const A = G.pts[i - 1], B = G.pts[i], [a, b] = S(A.x, A.y), [c2, d] = S(B.x, B.y); x.beginPath(); x.moveTo(a, b); x.lineTo(c2, d); x.strokeStyle = col(B.v, 66, .25 + .65 * (i / ci)); x.lineWidth = 1.2 + 2.2 * (B.a + 1) / 2; x.stroke(); }
        const [a, b] = S(G.pts[ci].x, G.pts[ci].y), [c2, d] = S(P.x, P.y); x.beginPath(); x.moveTo(a, b); x.lineTo(c2, d); x.strokeStyle = col(P.v, 70, .9); x.lineWidth = 2.5; x.stroke();
      }
      // zoom reveals detail: per-window ticks, timestamps, readouts
      if (cm.z > 1.5) { x.font = "9.5px 'JetBrains Mono'"; x.textAlign = "left"; G.pts.forEach((p, i) => { const [a, b] = S(p.x, p.y); x.fillStyle = "rgba(236,230,218,.4)"; x.fillRect(a - 1, b - 1, 2, 2); if (i % 5 === 0) x.fillText(fmt(p.t), a + 6, b - 6); }); }

      // L4 transitions + moments
      if (layers.has(4)) {
        D.transitions.forEach((tn, i) => {
          const A = G.regions.find(r => r.primary !== false && r.label === tn.from), B = G.regions.find(r => r.primary !== false && r.label === tn.to), q = G.at(tn.time), near = Math.abs(t - tn.time) < 3, on = sel?.type === "transition" && sel.i === i;
          if (A && B) { const [a1, b1] = S(A.x, A.y), [a2, b2] = S(B.x, B.y), mx = (a1 + a2) / 2 - (b2 - b1) * .18 * (1 + tn.strength), my = (b1 + b2) / 2 + (a2 - a1) * .18 * (1 + tn.strength); x.setLineDash([4, 6]); x.beginPath(); x.moveTo(a1, b1); x.quadraticCurveTo(mx, my, a2, b2); x.strokeStyle = `rgba(255,220,180,${on || near ? .6 : .13 + tn.strength * .15})`; x.lineWidth = .8 + tn.strength * 1.6; x.stroke(); x.setLineDash([]); }
          const [a, b] = S(q.x, q.y), s = 5 + tn.strength * 4; x.save(); x.translate(a, b); x.rotate(.785); x.strokeStyle = `rgba(255,232,200,${on || near ? 1 : .7})`; x.lineWidth = 1.4; x.strokeRect(-s / 2, -s / 2, s, s); x.restore();
          if (near || on) { const ph = (time * .9) % 1; x.beginPath(); x.arc(a, b, 10 + ph * 26, 0, 7); x.strokeStyle = `rgba(255,220,180,${.6 * (1 - ph)})`; x.stroke(); }
        });
        D.moments.forEach((m, i) => { const q = G.at(m.time), [a, b] = S(q.x, q.y), near = Math.abs(t - m.time) < 3, pul = near ? 3 * Math.sin(time * 6) : 0; x.beginPath(); x.arc(a, b, 8 + pul, 0, 7); x.strokeStyle = col(q.v, 80, .9); x.lineWidth = 1.2; x.stroke(); x.beginPath(); x.arc(a, b, 2, 0, 7); x.fillStyle = col(q.v, 85, 1); x.fill(); if (cm.z > 1.2 || near || (sel?.type === "moment" && sel.i === i)) { x.font = "10px 'JetBrains Mono'"; x.textAlign = "left"; x.fillStyle = "rgba(236,230,218,.75)"; x.fillText(fmt(m.time), a + 12, b + 3); } });
      }

      // playhead
      const [px, py] = S(P.x, P.y), gl = x.createRadialGradient(px, py, 0, px, py, 44); gl.addColorStop(0, col(P.v, 80, .7)); gl.addColorStop(1, col(P.v, 60, 0)); x.fillStyle = gl; x.beginPath(); x.arc(px, py, 44, 0, 7); x.fill();
      x.beginPath(); x.arc(px, py, 10 + (P.a + 1.2) * 2.2 * Math.sin(time * 4), 0, 7); x.strokeStyle = "rgba(255,255,255,.5)"; x.lineWidth = 1; x.stroke(); x.beginPath(); x.arc(px, py, 4, 0, 7); x.fillStyle = "#fff"; x.fill();
      if (cm.z > 1.5) { x.font = "10px 'JetBrains Mono'"; x.textAlign = "left"; x.fillStyle = "#fff"; x.fillText(`A ${P.a.toFixed(2)}  V ${P.v.toFixed(2)}`, px + 14, py + 20); }
      id = requestAnimationFrame(draw);
    };
    id = requestAnimationFrame(draw); return () => { cancelAnimationFrame(id); ro.disconnect(); };
  }, [G, layers, filter, sel, D]);

  const pick = s => { setSel(s); seek(s.type === "region" ? D.emotions[s.i].start : s.type === "transition" ? D.transitions[s.i].time - 1.5 : D.moments[s.i].time); };
  const down = e => { drag.current = { x: e.clientX, y: e.clientY, moved: false }; e.currentTarget.setPointerCapture(e.pointerId); };
  const move = e => { const d = drag.current; if (!d) return; const dx = e.clientX - d.x, dy = e.clientY - d.y; if (Math.hypot(dx, dy) > 4) d.moved = true; if (d.moved) { const { cm, k } = st.current; cm.follow = false; cm.x -= (e.clientX - d.px || dx * 0 + (e.movementX || 0)) / (cm.z * k); cm.y -= (e.movementY || 0) / (cm.z * k); d.px = e.clientX; } };
  const up = e => {
    const d = drag.current; drag.current = null; if (!d || d.moved) return;
    const r = ref.current.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, { S, k, cm } = st.current;
    for (const [i, tn] of D.transitions.entries()) { const q = G.at(tn.time), [a, b] = S(q.x, q.y); if (Math.hypot(a - mx, b - my) < 16) return pick({ type: "transition", i }); }
    for (const [i, m] of D.moments.entries()) { const q = G.at(m.time), [a, b] = S(q.x, q.y); if (Math.hypot(a - mx, b - my) < 14) return pick({ type: "moment", i }); }
    let best = null, bd = 9; G.regions.forEach(rg => { const [a, b] = S(rg.x, rg.y), dd = Math.hypot(a - mx, b - my) / (rg.r * cm.z * k); if (dd < .9 && dd < bd) { bd = dd; best = rg; } });
    if (best) return pick({ type: "region", i: best.k });
    let bp = null, bpd = 24; G.pts.forEach(p => { const [a, b] = S(p.x, p.y), dd = Math.hypot(a - mx, b - my); if (dd < bpd) { bpd = dd; bp = p; } }); if (bp) seek(bp.t);
  };
  const zoom = f => { cam.current.tz = clamp(cam.current.tz * f, .6, 3.5); };
  return (
    <div className="map">
      <canvas ref={ref} tabIndex={0} aria-label="Emotional Map: the path the track takes through valence–arousal space" onPointerDown={down} onPointerMove={move} onPointerUp={up} />
      <div className="hud tr"><button className="chip" onClick={() => zoom(1.4)} aria-label="Zoom in">+</button><button className="chip" onClick={() => zoom(1 / 1.4)} aria-label="Zoom out">−</button><button className="chip" onClick={() => { cam.current.follow = true; cam.current.tz = 1; }}>Follow playhead</button></div>
    </div>
  );
}

const Ev = ({ l, d }) => <div className="ev"><span>{l}</span><i><u style={{ left: d < 0 ? `${50 + d * 120}%` : "50%", width: `${Math.min(50, Math.abs(d) * 120)}%`, background: d < 0 ? "var(--cool)" : "var(--amb)" }} /></i><b>{d > .02 ? "↑" : d < -.02 ? "↓" : "–"}</b></div>;
const KV = ({ k, v }) => <div className="kv"><span>{k}</span><b style={{ fontWeight: 400 }}>{v}</b></div>;

function Panel({ D, sel, layers, t }) {
  const P = D.emotions.filter(e => e.primary !== false), M = D.model;
  const lv = x => (x > .3 ? "high" : x < -.3 ? "low" : "moderate");
  const modelLine = c => layers.has(6) && <div className="mono" style={{ marginTop: "auto", paddingTop: 12 }}>{M.name} v{M.version} · {M.dataset} · {M.window} window{c != null ? ` · confidence ${c}` : ""}</div>;
  if (sel?.type === "region") {
    const e = D.emotions[sel.i], s = D.trajectory.filter(p => p.time >= e.start && p.time <= e.end), a = mean(s.map(p => p.arousal)), v = mean(s.map(p => p.valence)), pi = P.indexOf(e), pr = P[pi - 1], nx = P[pi + 1];
    return <div className="card panel"><div className="mono">Predicted emotional state</div><h3 className="serif">{e.label}</h3><div className="mono">{fmt(e.start)} — {fmt(e.end)}</div>
      <div><KV k="Intensity" v={e.intensity} /><KV k="Model confidence" v={e.confidence} /><KV k="Arousal" v={a.toFixed(2)} /><KV k="Valence" v={v.toFixed(2)} /></div>
      <p>The model detected a sustained lean toward {v < 0 ? "lower" : "higher"} valence with {lv(a)} arousal.{pr || nx ? ` Before: ${pr ? pr.label : "the opening"}. After: ${nx ? nx.label : "the close"}.` : ""}</p>
      {layers.has(5) && <><div className="mono">Acoustic evidence: this state vs. track average</div>{evRegion(D, e).map(o => <Ev key={o.l} {...o} />)}<div className="mono">Associated with the model's output, not proven causes.</div></>}{modelLine(e.confidence)}</div>;
  }
  if (sel?.type === "transition") {
    const tn = D.transitions[sel.i], big = FK.filter(([k]) => Math.abs(tn.deltas[k]) > .05);
    return <div className="card panel"><div className="mono">Emotional shift</div><h3 className="serif" style={{ fontSize: 34, textTransform: "capitalize" }}>{tn.from} → {tn.to}</h3><div className="mono">{fmt(tn.time)}</div>
      <div><KV k="Transition strength" v={tn.strength} /><KV k="Harmonic change" v={tn.harmony > .06 ? "changed" : "stable"} /></div>
      <p>The transition coincides with {big.length ? big.map(([k, l]) => `${tn.deltas[k] > 0 ? "higher" : "lower"} ${l.toLowerCase()}`).join(", ") : "only small acoustic changes"}.</p>
      {layers.has(5) && <><div className="mono">Change: 10 s after vs. 10 s before</div>{FK.map(([k, l]) => <Ev key={k} l={l} d={tn.deltas[k]} />)}<div className="mono">Model-associated changes, not causes.</div></>}{modelLine()}</div>;
  }
  if (sel?.type === "moment") {
    const m = D.moments[sel.i], p = D.trajectory[Math.round(m.time / 2)], e = D.emotions.filter(x => x.primary !== false && m.time <= x.end)[0];
    return <div className="card panel"><div className="mono">Emotional moment</div><h3 className="serif" style={{ fontSize: 34 }}>{m.title}</h3><div className="mono">{fmt(m.time)}</div><div><KV k="Arousal" v={p.arousal.toFixed(2)} /><KV k="Valence" v={p.valence.toFixed(2)} /><KV k="Active state" v={e?.label} /></div>{modelLine()}</div>;
  }
  const cur = D.emotions.filter(e => t >= e.start && t <= e.end).sort((a, b) => b.intensity - a.intensity);
  return <div className="card panel"><div className="mono">Now, at {fmt(t)}</div>{cur.map(e => <div key={e.label}><div style={{ display: "flex", justifyContent: "space-between" }}><span className="serif" style={{ fontSize: 30, textTransform: "capitalize" }}>{e.label}</span><span className="mono">conf {e.confidence}</span></div><div style={{ height: 3, background: "var(--ln)", marginTop: 4 }}><div style={{ width: `${e.intensity * 100}%`, height: "100%", background: "var(--amb)", transition: "width .5s" }} /></div></div>)}
    <p style={{ color: "var(--mute)", marginTop: "auto" }}>Select a region, a diamond (transition) or a ring (moment) on the map. Each shows what changed in the sound around it.</p>{modelLine()}</div>;
}

/* ══════════════════════ emotional journey (scrub timeline) ══════════════════════ */
const curve = p => { let d = `M${p[0]}`; for (let i = 1; i < p.length - 1; i++) d += `Q${p[i]} ${(p[i][0] + p[i + 1][0]) / 2},${(p[i][1] + p[i + 1][1]) / 2}`; return d + `L${p[p.length - 1]}`; };
function Timeline({ D, ui, seek }) {
  const [hv, setHv] = useState(null), W = 1000, dur = D.song.duration, X = t => t / dur * W, Y = v => 110 - v * 90, T = D.trajectory;
  const prim = D.emotions.filter(e => e.primary !== false), pe = t => prim.find(e => t <= e.end) || prim[prim.length - 1];
  const A = curve(T.map(p => [X(p.time), Y(p.arousal)])), V = curve(T.map(p => [X(p.time), Y(p.valence)]));
  const band = [...T.map(p => `${X(p.time)},${Y(p.arousal) - (1 - pe(p.time).confidence) * 60}`), ...[...T].reverse().map(p => `${X(p.time)},${Y(p.arousal) + (1 - pe(p.time).confidence) * 60}`)].join(" ");
  const mv = e => { const r = e.currentTarget.getBoundingClientRect(); setHv(clamp((e.clientX - r.left) / r.width, 0, 1) * dur); };
  const hp = hv != null && T[Math.round(hv / 2)], he = hv != null && D.emotions.filter(e => hv >= e.start && hv <= e.end);
  return (
    <div className="tl" onMouseMove={mv} onMouseLeave={() => setHv(null)} onClick={() => hv != null && seek(hv)}>
      {hv != null && <div className="tip" style={{ left: `${clamp(hv / dur * 100, 8, 92)}%` }}><b>{fmt(hv)}</b> · A {hp.arousal.toFixed(2)} · V {hp.valence.toFixed(2)}{he.map(e => <div key={e.label} className="mono" style={{ color: "var(--ink)" }}>{e.label} · intensity {e.intensity} · conf {e.confidence}</div>)}</div>}
      <svg viewBox={`0 0 ${W} 250`} style={{ marginTop: 44 }}>
        <line x1="0" x2={W} y1={Y(0)} y2={Y(0)} stroke="var(--ln)" /><polygon points={band} fill="var(--cool)" opacity=".09" />
        {prim.map(e => <g key={e.label}><rect x={X(e.start)} y="222" width={X(e.end - e.start)} height="6" fill={col(mean(T.filter(p => p.time >= e.start && p.time <= e.end).map(p => p.valence)), 58, .35 + e.intensity * .5)} /><text x={X(e.start) + 5} y="246" fill="#8993a8" fontSize="11" fontFamily="Instrument Sans">{e.label}</text></g>)}
        {D.transitions.map((tn, i) => <g key={i}><line x1={X(tn.time)} x2={X(tn.time)} y1="6" y2="222" stroke="rgba(255,224,190,.25)" strokeDasharray="2 5" /><rect x={X(tn.time) - 4} y="2" width="8" height="8" transform={`rotate(45 ${X(tn.time)} 6)`} fill="none" stroke="#ffe0be" /></g>)}
        {D.moments.map((m, i) => <circle key={i} cx={X(m.time)} cy={Y(T[Math.round(m.time / 2)].arousal)} r="5" fill="none" stroke="#fff" />)}
        <path className="draw" pathLength="1" d={A} fill="none" stroke="var(--cool)" strokeWidth="2" /><path className="draw" pathLength="1" d={V} fill="none" stroke="var(--amb)" strokeWidth="2" />
        <line x1={X(ui.t)} x2={X(ui.t)} y1="0" y2="222" stroke="#fff" strokeWidth="1" />
        {hv != null && <line x1={X(hv)} x2={X(hv)} y1="0" y2="222" stroke="rgba(255,255,255,.3)" />}
      </svg>
      <div style={{ display: "flex", gap: 22, marginTop: 6 }} className="mono"><span style={{ color: "var(--cool)" }}>— Arousal</span><span style={{ color: "var(--amb)" }}>— Valence</span><span>Shaded band: model uncertainty</span><span>◇ Transition · ○ Moment</span></div>
    </div>
  );
}

/* ══════════════════════ heatmaps, sparks, sections ══════════════════════ */
const RAMP = [[8, 12, 26], [24, 58, 104], [70, 150, 176], [242, 166, 90], [252, 238, 210]];
const ramp = v => { const f = clamp(v, 0, .999) * 4, i = Math.floor(f), u = f - i; return RAMP[i].map((c, k) => c + (RAMP[i + 1][k] - c) * u); };
function Heat({ M, labels, ui, dur, seek, rh = 20 }) {
  const r = useRef();
  useEffect(() => { const c = r.current, x = c.getContext("2d"), R = M.length, C = M[0].length; c.width = C; c.height = R; const im = x.createImageData(C, R); M.forEach((row, i) => row.forEach((v, j) => im.data.set([...ramp(v).map(Math.round), 255], (i * C + j) * 4))); x.putImageData(im, 0, 0); }, [M]);
  return <div className="heat"><div className="lab mono" style={{ height: M.length * rh }}>{labels.map(l => <span key={l}>{l}</span>)}</div><div style={{ position: "relative" }}><canvas ref={r} style={{ height: M.length * rh }} onClick={e => { const b = e.currentTarget.getBoundingClientRect(); seek((e.clientX - b.left) / b.width * dur); }} /><div className="ph" style={{ left: `${ui.t / dur * 100}%` }} /></div></div>;
}
function Spark({ v, color, ui, dur }) {
  const p = v.map((y, i) => [i / (v.length - 1) * 200, 44 - clamp(y, 0, 1) * 40]), x = ui.t / dur * 200;
  return <svg viewBox="0 0 200 48" style={{ width: "100%", height: 52 }}><polygon points={`0,48 ${p.join(" ")} 200,48`} fill={color} opacity=".12" /><path className="draw" pathLength="1" d={curve(p)} fill="none" stroke={color} strokeWidth="1.5" /><line x1={x} x2={x} y1="0" y2="48" stroke="#fff" opacity=".6" /></svg>;
}
const Mini = ({ v, color }) => <svg viewBox="0 0 120 40" style={{ width: "100%", height: 46 }}>{v.map((y, i) => <rect key={i} x={i * (120 / v.length) + 1} width={120 / v.length - 2.5} y={40 - y * 38} height={y * 38} fill={color} opacity=".75" />)}</svg>;

function Sections({ D, ui, seek }) {
  const F = D.features, n = F.rms.length, dur = D.song.duration;
  const secs = [...Array(6)].map((_, s) => { const a = Math.floor(s * n / 6), b = Math.floor((s + 1) * n / 6), sl = k => F[k].slice(a, b), tj = D.trajectory.slice(a, b), ch = F.chroma.map(r => mean(r.slice(a, b))); return { s, t0: s * dur / 6, t1: (s + 1) * dur / 6, rms: mean(sl("rms")), rv: std(sl("rms")), rs: slope(sl("rms")), sc: mean(sl("spectral_centroid")), on: mean(sl("onset_strength")), zcr: mean(sl("zcr")), pc: NOTES[ch.indexOf(Math.max(...ch))], A: mean(tj.map(p => p.arousal)), V: mean(tj.map(p => p.valence)), em: (D.emotions.filter(e => e.primary !== false && (s + .5) * dur / 6 <= e.end)[0] || {}).label }; });
  return <div className="grid g3">{secs.map((c, i) => { const pv = secs[i - 1], ch = pv ? Math.abs(c.rms - pv.rms) + Math.abs(c.sc - pv.sc) : 0; return (
    <button key={i} className={"card sec" + (ui.t >= c.t0 && ui.t < c.t1 ? " on" : "")} onClick={() => seek(c.t0)}>
      <div className="mono">{fmt(c.t0)}–{fmt(c.t1)}</div><div className="serif" style={{ fontSize: 28, textTransform: "capitalize" }}>{c.em}</div>
      <KV k="Arousal / Valence" v={`${c.A.toFixed(2)} / ${c.V.toFixed(2)}`} /><KV k="RMS (var, slope)" v={`${c.rms.toFixed(2)} (${c.rv.toFixed(2)}, ${c.rs > 0 ? "+" : ""}${c.rs.toFixed(2)})`} /><KV k="Centroid · ZCR · onset" v={`${c.sc.toFixed(2)} · ${c.zcr.toFixed(2)} · ${c.on.toFixed(2)}`} /><KV k="Dominant pitch class" v={c.pc} /><KV k="Change from previous" v={pv ? (ch > .3 ? "large" : ch > .12 ? "moderate" : "small") : "—"} />
    </button>); })}</div>;
}

/* ══════════════════════ analysis page ══════════════════════ */
function Analysis({ D, src }) {
  const { el, tr, ui, seek, play } = useTransport(D, src), [sel, setSel] = useState(null), [layers, setLayers] = useState(new Set([1, 2, 3, 4, 5, 6])), [filter, setFilter] = useState(null), [journey, setJourney] = useState(false);
  const F = D.features, dur = D.song.duration, tog = k => setLayers(s => { const n = new Set(s); n.has(k) ? n.delete(k) : n.add(k); return n; });
  useEffect(() => {
    if (!journey) return; const stops = [{ time: 0, sel: null }, ...D.moments.map((m, i) => ({ time: m.time, sel: { type: "moment", i } })), ...D.transitions.map((x, i) => ({ time: x.time - 1.5, sel: { type: "transition", i } }))].sort((a, b) => a.time - b.time);
    let i = 0, id; const step = () => { if (i >= stops.length) { setJourney(false); play(false); return; } const s = stops[i++]; seek(s.time); setSel(s.sel); play(true); id = setTimeout(step, 5200); }; step(); return () => clearTimeout(id);
  }, [journey]); // eslint-disable-line
  const act = D.emotions.filter(e => e.primary !== false && ui.t <= e.end)[0];
  const mc = F.chroma.map(r => mean(r)), tonic = mc.indexOf(Math.max(...mc)), minor = mc[(tonic + 3) % 12] > mc[(tonic + 4) % 12], top = [...mc.map((v, i) => [NOTES[i], v])].sort((a, b) => b[1] - a[1]).slice(0, 3);
  const hch = F.chroma[0].map((_, i) => i ? clamp(mean(F.chroma.map(r => Math.abs(r[i] - r[i - 1]))) * 4, 0, 1) : 0), tempo = mean(F.tempo);
  const layerNames = [[1, "Landscape"], [2, "States"], [3, "Path"], [4, "Moments"], [5, "Evidence"], [6, "Model"]];
  return (
    <div>
      <audio ref={el} src={src || undefined} onPlay={() => (tr.current.playing = true)} onPause={() => (tr.current.playing = false)} onEnded={() => (tr.current.playing = false)} />
      <section className="blk" style={{ paddingTop: 120 }}>
        <div className="mono">Track</div><h2 className="serif" style={{ fontSize: "clamp(38px,6vw,72px)" }}>{D.song.title}</h2>
        <div className="mono" style={{ marginBottom: 20 }}>{D.song.artist} · {fmt(dur)}{!src && " · demo track (silent playhead; upload audio to hear it)"}</div>
        <div className="card player"><button className="pbtn" onClick={() => play(!ui.playing)} aria-label={ui.playing ? "Pause" : "Play"}>{ui.playing ? <svg width="18" height="18"><rect x="3" y="2" width="4" height="14" fill="currentColor" /><rect x="11" y="2" width="4" height="14" fill="currentColor" /></svg> : <svg width="18" height="18"><path d="M4 2l12 7-12 7z" fill="currentColor" /></svg>}</button><div style={{ flex: 1 }}><Wave D={D} ui={ui} seek={seek} /></div><div className="mono" style={{ width: 90, textAlign: "right" }}>{fmt(ui.t)} / {fmt(dur)}</div></div>
      </section>

      <section className="blk" id="journey">
        <div className="mono">What is happening emotionally?</div><h2 className="serif">The Emotional Map</h2>
        <p className="lead">The path this track takes through an emotional space: valence runs left to right, arousal bottom to top. Territories are the model's predicted states; brighter, larger ones are more intense, and softer ones are less certain.</p>
        <div className="chips" style={{ marginTop: 0, marginBottom: 12 }}>
          <button className={"chip " + (journey ? "on" : "")} onClick={() => setJourney(j => !j)}>{journey ? "Stop the journey" : "Explore the Journey"}</button>
          {layerNames.map(([k, n]) => <button key={k} className={"chip" + (layers.has(k) ? " on" : "")} aria-pressed={layers.has(k)} onClick={() => tog(k)}>{k} · {n}</button>)}
        </div>
        <div className="mapwrap"><EmotionalMap {...{ D, tr, seek, play, sel, setSel, layers, filter, journey }} /><Panel D={D} sel={sel} layers={layers} t={ui.t} /></div>
        <div className="chips">{EMOTIONS.map(e => <button key={e} className={"chip" + (filter === e ? " on" : "")} aria-pressed={filter === e} onClick={() => setFilter(f => (f === e ? null : e))} style={{ textTransform: "capitalize" }}>{e}</button>)}</div>
        <div className="mono" style={{ marginTop: 10 }}>Drag to pan · buttons to zoom (zoomed-in views reveal per-window timestamps) · click a region, diamond or ring · click the path to jump there. Predicted emotional state: {act?.label}.</div>
        <h2 className="serif" style={{ fontSize: 30, marginTop: 56 }}>Emotional journey over time</h2>
        <div className="card" style={{ paddingTop: 0 }}><Timeline D={D} ui={ui} seek={seek} /></div>
      </section>

      <section className="blk"><div className="mono">Where does it change?</div><h2 className="serif">Emotional moments</h2><div style={{ borderTop: "1px solid var(--ln)" }}>
        {D.moments.map((m, i) => <button key={i} className="mom" onClick={() => { setSel({ type: "moment", i }); seek(m.time); document.getElementById("journey").scrollIntoView(); }}><span className="serif">{fmt(m.time)}</span><span>{m.title}</span></button>)}
        {D.transitions.map((tn, i) => <button key={"t" + i} className="mom" onClick={() => { setSel({ type: "transition", i }); seek(tn.time - 1.5); document.getElementById("journey").scrollIntoView(); }}><span className="serif">{fmt(tn.time)}</span><span style={{ textTransform: "capitalize" }}>Transition: {tn.from} → {tn.to} <span className="mono">(strength {tn.strength})</span></span></button>)}</div></section>

      <section className="blk"><div className="mono">What changes in the sound?</div><h2 className="serif">Audio DNA</h2><div className="grid g3">
        <div className="card"><div className="mono">Energy (RMS)</div><Spark v={F.rms} color="#f2a65a" ui={ui} dur={dur} /><KV k="Average" v={mean(F.rms).toFixed(2)} /><KV k="Variation / slope" v={`${std(F.rms).toFixed(2)} / ${slope(F.rms) > 0 ? "+" : ""}${slope(F.rms).toFixed(2)}`} /></div>
        <div className="card"><div className="mono">Spectral character</div><Spark v={F.spectral_centroid} color="#5fb0d6" ui={ui} dur={dur} /><KV k="Mean centroid (brightness)" v={mean(F.spectral_centroid).toFixed(2)} /><KV k="ZCR" v={mean(F.zcr).toFixed(2)} /></div>
        <div className="card"><div className="mono">Rhythmic activity</div><Spark v={F.onset_strength} color="#e9c98f" ui={ui} dur={dur} /><KV k="Mean onset strength" v={mean(F.onset_strength).toFixed(2)} /></div>
        <div className="card"><div className="mono">Tempo</div><div className="serif" style={{ fontSize: 54, lineHeight: 1 }}>{Math.round(tempo)}<span className="mono"> BPM est.</span></div><Spark v={F.tempo.map(v => (v - 100) / 24)} color="#8fd0e8" ui={ui} dur={dur} /><div className="mono">Estimated, not absolute. Range ±{(Math.max(...F.tempo) - tempo).toFixed(1)}</div></div>
        <div className="card"><div className="mono">Harmonic profile</div><Mini v={mc.map(v => v / Math.max(...mc))} color="#f2a65a" /><KV k="Estimated key" v={`${NOTES[tonic]} ${minor ? "minor" : "major"}`} /></div>
        <div className="card"><div className="mono">Timbre (13 MFCC means)</div><Mini v={F.mfcc.map(r => mean(r))} color="#5fb0d6" /><KV k="Coefficient spread" v={std(F.mfcc.map(r => mean(r))).toFixed(2)} /></div></div></section>

      <section className="blk"><h2 className="serif">Harmonic profile</h2>
        <div className="grid g2"><div className="card"><div className="mono" style={{ marginBottom: 8 }}>Chroma: pitch-class activity over time</div><Heat M={F.chroma} labels={NOTES} ui={ui} dur={dur} seek={seek} rh={18} /><div className="mono" style={{ margin: "14px 0 4px" }}>Harmonic change over time</div><Spark v={hch} color="#e9c98f" ui={ui} dur={dur} /></div>
          <div className="card"><div className="mono">Estimated key</div><div className="serif" style={{ fontSize: 60, lineHeight: 1.1 }}>{NOTES[tonic]} {minor ? "minor" : "major"}</div><p className="mono" style={{ margin: "6px 0 18px" }}>Estimated from the track's harmonic/chroma profile.</p><div className="mono">Dominant pitch classes</div>{top.map(([n, v]) => <div className="bar2" key={n}><span>{n}</span><i><u style={{ width: `${v / top[0][1] * 100}%`, background: "var(--amb)" }} /></i></div>)}</div></div>
        <h2 className="serif" style={{ fontSize: 30, marginTop: 44 }}>Rhythmic profile</h2>
        <div className="card"><div className="mono" style={{ marginBottom: 6 }}>Onset activity: where rhythm becomes more or less intense · estimated {Math.round(tempo)} BPM</div><Mini v={F.onset_strength.filter((_, i) => i % 2 === 0)} color="#e9c98f" /></div></section>

      <section className="blk"><h2 className="serif">MFCC signature</h2><div className="card"><Heat M={F.mfcc} labels={F.mfcc.map((_, i) => i + 1)} ui={ui} dur={dur} seek={seek} rh={16} /><div className="mono" style={{ marginTop: 8 }}>13 coefficients describing spectral and timbral structure.</div></div></section>

      <section className="blk"><h2 className="serif">Section breakdown</h2><Sections D={D} ui={ui} seek={seek} /></section>

      <section className="blk"><div className="mono">What does the model associate with the change?</div><h2 className="serif">Feature associations</h2><p className="lead">Model feature relationships between audio features and the predicted emotional representation. These are statistical associations, not claims of causation.</p>
        <div className="grid g2">{[["Associated with valence", D.associations.valence], ["Associated with arousal", D.associations.arousal]].map(([t, rows]) => <div className="card" key={t}><div className="mono" style={{ marginBottom: 8 }}>{t}</div>{rows.map(([n, v]) => <div className="bar2" key={n}><span>{n}</span><i><u style={{ left: v < 0 ? `${50 + v * 50}%` : "50%", width: `${Math.abs(v) * 50}%`, background: v < 0 ? "var(--cool)" : "var(--amb)" }} /></i><b>{v > 0 ? "+" : ""}{v.toFixed(2)}</b></div>)}</div>)}</div></section>

      <section className="blk"><h2 className="serif">Learned audio representation</h2><div className="card soon"><span className="badge">Coming soon</span><p style={{ margin: "14px 0", maxWidth: "60ch" }}>Audio → spectrogram → neural audio encoder (CNN, transformer or pretrained) → embedding → emotional representation. Embeddings will be compared with the handcrafted features above.</p><dl><dt>Model used</dt><dd>Not yet connected</dd><dt>Dimensionality</dt><dd>—</dd><dt>Similarity / clustering</dt><dd>Planned</dd></dl></div></section>

      <section className="blk"><div className="mono">How does this compare with other music?</div><h2 className="serif">Similar emotional journeys</h2><p className="lead">Not "which songs sound similar" but "which songs move emotionally in a similar way". Sample data shown.</p>
        <div className="grid g3">{D.similar_tracks.map(s => { const R = rnd(s.seed), A2 = D.trajectory.map((p, i) => [i / (D.trajectory.length - 1) * 200, 44 - ((p.arousal + Math.sin(i / 6 + s.seed) * (1 - s.similarity) * 2 + (R() - .5) * .08 + 1) / 2) * 40]), A1 = D.trajectory.map((p, i) => [i / (D.trajectory.length - 1) * 200, 44 - (p.arousal + 1) / 2 * 40]); return <div className="card" key={s.title}><svg viewBox="0 0 200 48" style={{ width: "100%" }}><path d={curve(A1)} fill="none" stroke="var(--amb)" strokeWidth="1.6" /><path d={curve(A2)} fill="none" stroke="var(--cool)" strokeDasharray="3 3" /></svg><div className="serif" style={{ fontSize: 24 }}>{s.title}</div><div className="mono">{s.artist} · journey similarity {s.similarity}</div></div>; })}</div></section>

      <section className="blk"><h2 className="serif">Model information</h2><div className="card"><dl><dt>Model</dt><dd>{D.model.name} v{D.model.version}</dd><dt>Training dataset</dt><dd>{D.model.dataset}</dd><dt>Representation</dt><dd>{D.model.representation}</dd><dt>Targets</dt><dd>{D.model.targets}</dd><dt>Analysis window</dt><dd>{D.model.window}</dd><dt>Uncertainty</dt><dd>Shown as softer territories and the shaded band on the timeline</dd><dt>Analysis date</dt><dd>{D.model.analyzed}</dd></dl></div></section>
      <footer>Muse is an experimental machine-learning interpretation system. Emotion is subjective and human annotations are perceptions, not universal measurements. Everything shown is a predicted emotional state with its model confidence, not a statement of what a song "is".</footer>
    </div>
  );
}

/* ══════════════════════ pages ══════════════════════ */
const RESEARCH = ["Emotional trajectories across many songs", "Arousal/valence maps of a corpus", "Feature distributions", "Emotional clustering", "Similarity maps", "Genre comparisons", "Temporal patterns", "Cross-cultural comparisons", "Model comparisons", "Learned embedding visualizations"];
export default function App() {
  const [view, setView] = useState("home"), [D, setD] = useState(null), [src, setSrc] = useState(null);
  const go = v => { setView(v); scrollTo(0, 0); };
  return (
    <>
      <style>{CSS}</style>
      <nav><button className="logo serif" onClick={() => go("home")}>Muse</button><div className="links"><button className={view === "analyze" ? "on" : ""} onClick={() => go("analyze")}>Analyze</button><button className={view === "explore" ? "on" : ""} onClick={() => go("explore")}>Explore</button></div></nav>
      {view === "home" && <>
        <header className="hero"><Hero /><div className="in"><h1 className="serif">Muse</h1><h3 className="serif">Mapping the emotional journey of music.</h3><p>An experimental machine-learning system exploring how emotion evolves through sound.</p><div className="cta"><button className="btn p" onClick={() => go("analyze")}>Analyze a track</button><button className="btn" onClick={() => go("explore")}>Explore the science</button></div></div></header>
        <section className="blk"><p className="quote serif">Emotion in music is not a single label. It is a journey.</p><p className="lead" style={{ marginTop: 22 }}>A song may move from serenity to longing, through tension and awe, into catharsis and reflection. Muse follows that movement using the audio alone.</p></section>
        <section className="blk"><div className="pipe">{[["Sound", "The raw audio, no lyrics"], ["Acoustic structure", "Energy, spectrum, rhythm, harmony"], ["Learned representation", "Embeddings from audio encoders"], ["Emotional representation", "Arousal and valence"], ["Higher-order emotions", "Longing, awe, catharsis…"], ["Trajectory and transitions", "How it moves, where it turns"], ["Emotional similarity", "Songs that move alike"]].map(([a, b]) => <div key={a}><b>{a}</b>{b}</div>)}</div></section>
        <footer>Muse is an experimental research project. Its outputs are model interpretations of perceived emotion, not objective facts about a song.</footer></>}
      {view === "analyze" && (D ? <Analysis D={D} src={src} key={D.song.title} /> : <Uploader onDone={(d, u) => { setD(d); setSrc(u); }} />)}
      {view === "explore" && <section className="blk" style={{ paddingTop: 140, minHeight: "100vh" }}><div className="mono">Research</div><h2 className="serif">Explore the science</h2><p className="lead">Muse treats arousal and valence as a starting representation, then works toward learned higher-order emotions, transitions and emotional similarity. This page is built to take new research visualizations as modules.</p><div className="grid g3">{RESEARCH.map(r => <div key={r} className="card soon"><span className="badge">Planned</span><div className="serif" style={{ fontSize: 22, marginTop: 10 }}>{r}</div></div>)}</div></section>}
    </>
  );
}
