"""
circuit_3d.py
=============
"Circuit Lab": an interactive 3D model and an animated 2D schematic of the
Series RLC circuit, both driven by the SIMULATED data (not by a separate
cartoon animation).

What the animation shows, frame by frame, from the chosen solution:
  * moving charge dots  -> speed and direction follow the computed current i(t)
                           (conventional current direction)
  * resistor glow       -> power dissipated, R i^2
  * rings on inductor   -> magnetic field strength, proportional to |i|
  * capacitor glow      -> stored charge / voltage vC
  * voltage bars        -> V_R, V_L, V_C at that instant (they add up to Vs: KVL)
  * live readout, energy bars and a mini graph with a time cursor

The 3D library (three.js r149, MIT licence) is bundled in components/static
so the page works without internet.
"""

from __future__ import annotations

import functools
import json
import math
import os

import numpy as np

_STATIC = os.path.join(os.path.dirname(__file__), "static")

# Resistor colour code (digit -> colour)
_BAND = ["#1a1a1a", "#7b3f00", "#d62d20", "#ff7f00", "#ffd700",
         "#2e8b57", "#1f4fd1", "#7f3fbf", "#808080", "#f5f5f5"]
_GOLD, _SILVER = "#c9a227", "#c0c0c0"


@functools.lru_cache(maxsize=1)
def _three_js() -> str:
    with open(os.path.join(_STATIC, "three.min.js"), encoding="utf-8") as fh:
        return fh.read()


def resistor_bands(R: float) -> list[str]:
    """4-band colour code (2 digits, multiplier, 5 % tolerance) for R in ohms."""
    if R <= 0 or not math.isfinite(R):
        return [_BAND[0], _BAND[0], _BAND[0], _GOLD]
    exp = math.floor(math.log10(R)) - 1
    digits = round(R / 10 ** exp)
    if digits >= 100:
        digits //= 10
        exp += 1
    d1, d2 = divmod(int(digits), 10)
    if exp >= 0:
        mult = _BAND[min(exp, 9)]
    else:
        mult = _GOLD if exp == -1 else _SILVER
    return [_BAND[d1], _BAND[d2], mult, _GOLD]


def _si(value: float, unit: str) -> str:
    a = abs(value)
    for f, s in [(1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n")]:
        if a >= f * 0.9995:
            return f"{value / f:.4g} {s}{unit}"
    return f"{value:.3g} {unit}"


def build_payload(sol: dict, p, source: str, classification: str, frames: int = 900) -> dict:
    """Down-sample a solution and derive the quantities the animation needs."""
    t = np.asarray(sol["t"])
    q = np.asarray(sol["q"])
    i = np.asarray(sol["i"])
    vc = q / p.C
    vr = p.R * i
    # V_L is taken from the data as L*di/dt (central differences), so the live
    # "V_R + V_L + V_C" readout is a genuine check of KVL, not a tautology.
    vl = p.L * np.gradient(i, t)
    w_c = q ** 2 / (2 * p.C)
    w_l = 0.5 * p.L * i ** 2
    pr = p.R * i ** 2
    w_r = np.concatenate([[0.0], np.cumsum(0.5 * (pr[1:] + pr[:-1]) * np.diff(t))])
    idx = np.unique(np.linspace(0, len(t) - 1, min(frames, len(t))).round().astype(int))

    def r(a):
        a = np.asarray(a)[idx]
        a = np.where(np.isfinite(a), a, 0.0)
        return [float(f"{x:.6g}") for x in a]

    return {
        "t": r(t), "q": r(q), "i": r(i), "vc": r(vc), "vr": r(vr), "vl": r(vl),
        "wc": r(w_c), "wl": r(w_l), "wr": r(w_r), "pr": r(pr),
        "Vs": p.Vs, "R": p.R, "L": p.L, "C": p.C,
        "labels": {"Vs": _si(p.Vs, "V"), "R": _si(p.R, "Ω"), "L": _si(p.L, "H"),
                   "C": _si(p.C, "F")},
        "bands": resistor_bands(p.R),
        "source": source, "classification": classification,
        "finite": bool(np.all(np.isfinite(q)) and np.all(np.isfinite(i))),
    }


def circuit_lab_html(payload: dict, start_view: str = "3d", height: int = 660) -> str:
    """Full HTML page (for st.components.v1.html) with the three.js library inlined."""
    return (_TEMPLATE.replace("__HEIGHT__", str(height))
            .replace("__VIEW__", start_view)
            .replace("__DATA__", json.dumps(payload))
            .replace("__THREE__", _three_js()))


_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  * { box-sizing: border-box; }
  body { margin:0; font-family: "Segoe UI", Roboto, Arial, sans-serif; color:#1f2933; background:#fff; }
  .wrap { display:flex; gap:12px; height:__HEIGHT__px; }
  .stage { flex:1; display:flex; flex-direction:column; border:1px solid #d5dbe3; border-radius:6px; overflow:hidden; min-width:0; }
  .bar { display:flex; align-items:center; gap:8px; padding:6px 8px; background:#f5f7fa; border-bottom:1px solid #d5dbe3; flex-wrap:wrap; font-size:13px; }
  .bar button, .bar select { font:inherit; padding:4px 10px; border:1px solid #b8c2cc; background:#fff; border-radius:4px; cursor:pointer; }
  .bar button.on { background:#1f4e79; color:#fff; border-color:#1f4e79; }
  .bar label { display:flex; align-items:center; gap:4px; cursor:pointer; }
  .sep { width:1px; height:22px; background:#d5dbe3; }
  .view { position:relative; flex:1; background:#eef1f5; min-height:0; }
  .view canvas { display:block; width:100%; height:100%; }
  #lbls div { position:absolute; transform:translate(-50%,-100%); background:rgba(255,255,255,.92); border:1px solid #c5ced8;
             border-radius:4px; padding:2px 6px; font-size:12px; white-space:nowrap; pointer-events:none; line-height:1.35; }
  #lbls b { color:#1f4e79; }
  .scrub { display:flex; align-items:center; gap:8px; padding:6px 10px; border-top:1px solid #d5dbe3; font-size:13px; background:#f5f7fa; }
  .scrub input { flex:1; }
  .side { width:300px; display:flex; flex-direction:column; gap:8px; overflow-y:auto; height:__HEIGHT__px; font-size:13px; }
  .box { border:1px solid #d5dbe3; border-radius:6px; padding:8px 10px; }
  .box h4 { margin:0 0 6px 0; font-size:13px; color:#52606d; font-weight:600; }
  table { width:100%; border-collapse:collapse; }
  td { padding:2px 0; } td.v { text-align:right; font-variant-numeric:tabular-nums; font-family:Consolas, monospace; }
  .eb { display:flex; align-items:center; gap:6px; margin:3px 0; }
  .eb span.n { width:26px; } .eb .tr { flex:1; height:10px; background:#edf0f3; border-radius:2px; overflow:hidden; }
  .eb .fl { height:100%; } .eb span.x { width:78px; text-align:right; font-family:Consolas, monospace; font-size:12px; }
  .kvl { margin-top:4px; padding-top:4px; border-top:1px dashed #d5dbe3; }
  .note { font-size:11.5px; color:#616e7c; }
  .now { border-left:3px solid #1f4e79; background:#f7f9fb; }
  #now { font-size:12.5px; line-height:1.4; }
  #msg { position:absolute; inset:0; display:none; align-items:center; justify-content:center; text-align:center; padding:30px; color:#9b1c1c; }
</style></head>
<body>
<div class="wrap">
  <div class="stage">
    <div class="bar">
      <button id="b3d">3D model</button><button id="b2d">Schematic</button>
      <span class="sep"></span>
      <button id="play">Pause</button>
      <select id="spd"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
      <label><input type="checkbox" id="loop" checked>Loop</label>
      <span class="sep"></span>
      <label><input type="checkbox" id="lab" checked>Labels</label>
      <select id="bars" title="Columns next to each part"><option value="v">Bars: voltage</option><option value="e" selected>Bars: energy</option><option value="off">Bars: off</option></select>
      <label><input type="checkbox" id="fld" checked>Field effects</label>
      <button id="rv">Reset view</button>
    </div>
    <div class="view" id="view"><canvas id="c3"></canvas><canvas id="c2" style="display:none"></canvas><div id="lbls"></div><div id="msg"></div></div>
    <div class="scrub"><span>t =</span><input type="range" id="ts" min="0" max="1000" value="0"><span id="tl" style="width:84px;text-align:right;font-family:Consolas,monospace"></span></div>
  </div>
  <div class="side">
    <div class="box"><h4 id="src"></h4>
      <table>
        <tr><td>Current i</td><td class="v" id="ri"></td></tr>
        <tr><td>V<sub>R</sub> = R·i</td><td class="v" id="rvr"></td></tr>
        <tr><td>V<sub>L</sub> = L·di/dt</td><td class="v" id="rvl"></td></tr>
        <tr><td>V<sub>C</sub> = q/C</td><td class="v" id="rvc"></td></tr>
        <tr><td>Charge q</td><td class="v" id="rq"></td></tr>
        <tr><td>Charge level</td><td class="v" id="rcl"></td></tr>
        <tr><td>Power in R</td><td class="v" id="rp"></td></tr>
      </table>
      <div class="kvl"><table><tr><td>V<sub>R</sub>+V<sub>L</sub>+V<sub>C</sub></td><td class="v" id="rk"></td></tr>
      <tr><td>Supply V<sub>s</sub></td><td class="v" id="rs"></td></tr></table></div>
    </div>
    <div class="box now"><h4>What is happening now</h4><div id="now" style="min-height:52px"></div></div>
    <div class="box"><h4>Energy (J)</h4>
      <div class="eb"><span class="n">W<sub>C</sub></span><div class="tr"><div class="fl" id="ec" style="background:#2f5fa8"></div></div><span class="x" id="xc"></span></div>
      <div class="eb"><span class="n">W<sub>L</sub></span><div class="tr"><div class="fl" id="el" style="background:#b87333"></div></div><span class="x" id="xl"></span></div>
      <div class="eb"><span class="n">W<sub>R</sub></span><div class="tr"><div class="fl" id="er" style="background:#c0392b"></div></div><span class="x" id="xr"></span></div>
      <div class="note">Stored in C, stored in L, and turned into heat in R so far.</div>
    </div>
    <div class="box"><h4>v<sub>C</sub>(t) and i(t) — click to jump</h4><canvas id="mini" width="268" height="150" style="cursor:pointer;width:268px;height:150px"></canvas>
      <div class="note"><span style="color:#1f4e79">■</span> v<sub>C</sub> (left scale) &nbsp; <span style="color:#d35400">■</span> i (right scale)</div></div>
    <div class="note">Drag to rotate · scroll to zoom · dots show conventional current; their speed follows the simulated i(t).</div>
  </div>
</div>
<script>__THREE__</script>
<script>
(function(){
const D = __DATA__;
const N = D.t.length, T = D.t[N-1];
const $ = id => document.getElementById(id);
const fmt = (x, u) => { const a=Math.abs(x); let s;
  if (a!==0 && (a<1e-3 || a>=1e5)) s = x.toExponential(3); else s = x.toFixed(a<1?5:4);
  return s + (u?' '+u:''); };
const maxAbs = a => a.reduce((m,x)=>Math.max(m,Math.abs(x)),0) || 1;
const iMax = maxAbs(D.i), vMax = Math.max(maxAbs(D.vc), maxAbs(D.vr), maxAbs(D.vl), Math.abs(D.Vs)) || 1;
const pMax = maxAbs(D.pr);
const wTot = Math.max(maxAbs(D.wc.map((x,k)=>x+D.wl[k]+D.wr[k])), 1e-30);
$('src').textContent = 'Live values — ' + D.source + ' (' + D.classification + ')';
$('rs').textContent = fmt(D.Vs,'V');
if (!D.finite) { $('msg').style.display='flex'; $('msg').textContent='This solution is numerically unstable (values overflow). Reduce the time step to animate it.'; }

// ---------- time state ----------
let tNow = 0, playing = true, speed = 1, view = "__VIEW__";
const PLAY_SECONDS = 9;              // the whole simulated window plays in ~9 s at 1x
function sample(arr, t) {           // linear interpolation on the (uniform) frame grid
  if (t <= D.t[0]) return arr[0];
  if (t >= T) return arr[N-1];
  const f = t / T * (N-1), k = Math.floor(f), w = f - k;
  return arr[k]*(1-w) + arr[k+1]*w;
}

// ---------- loop path shared by 2D and 3D ----------
// Rectangle, travelled clockwise (top view): top edge left->right, right edge, bottom, left.
const W = 8, H = 5, PER = 2*(W+H);
const SPANS = { R:[1.4,3.6], L:[4.6,6.8], C:[10.05,10.95], V:[22.4,24.6] };
function inComp(s){ for (const k in SPANS){ const a=SPANS[k]; if (s>=a[0]-0.05 && s<=a[1]+0.05) return true; } return false; }
function pathXY(s){ s = ((s%PER)+PER)%PER;      // x right, y "down" (towards viewer)
  if (s < W) return [-W/2+s, -H/2];
  if (s < W+H) return [W/2, -H/2+(s-W)];
  if (s < 2*W+H) return [W/2-(s-W-H), H/2];
  return [-W/2, H/2-(s-2*W-H)]; }
const NDOTS = 64; const dots = []; for (let k=0;k<NDOTS;k++) dots.push(k*PER/NDOTS);

// ---------- 3D ----------
let renderer=null, scene, camera, has3D=true;
const cam = { th: 0.0, ph: 0.88, r: 13.4 };
const lbl3 = {};
const anim = {};
try {
  renderer = new THREE.WebGLRenderer({canvas:$('c3'), antialias:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
} catch(e) { has3D = false; }

function mat(c, o){ return new THREE.MeshStandardMaterial(Object.assign({color:c, roughness:.55, metalness:.05}, o||{})); }
function cyl(r, len, m, axis){ const g = new THREE.CylinderGeometry(r, r, len, 40); const me = new THREE.Mesh(g, m);
  if (axis==='x') me.rotation.z = Math.PI/2; if (axis==='z') me.rotation.x = Math.PI/2; me.castShadow = true; return me; }
function textTex(txt, size, color, bg){ const c=document.createElement('canvas'); c.width=256; c.height=128; const g=c.getContext('2d');
  if (bg){ g.fillStyle=bg; g.fillRect(0,0,256,128); }
  g.fillStyle=color; g.font='bold '+size+'px Arial'; g.textAlign='center'; g.textBaseline='middle'; g.fillText(txt,128,64);
  const t = new THREE.CanvasTexture(c); t.encoding = THREE.sRGBEncoding; return t; }
function silk(txt, x, z, w){ const m = new THREE.Mesh(new THREE.PlaneGeometry(w||1.3, (w||1.3)/2),
  new THREE.MeshBasicMaterial({map:textTex(txt, 70, '#f2f2f2'), transparent:true}));
  m.rotation.x = -Math.PI/2; m.position.set(x, 0.161, z); scene.add(m); }

if (has3D) {
  scene = new THREE.Scene(); scene.background = new THREE.Color('#eef1f5');
  camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 0.75));
  const dl = new THREE.DirectionalLight(0xffffff, 0.85); dl.position.set(-5, 12, 7); dl.castShadow = true;
  dl.shadow.mapSize.set(2048,2048); Object.assign(dl.shadow.camera, {left:-9,right:9,top:9,bottom:-9}); scene.add(dl);

  // circuit board
  const board = new THREE.Mesh(new THREE.BoxGeometry(11.6, 0.3, 8.2), mat('#1d5236', {roughness:.85}));
  board.position.y = 0; board.receiveShadow = true; scene.add(board);
  const y = 0.48;                                   // height of the wire centre line
  const wireM = mat('#c9ced6', {metalness:.6, roughness:.35});
  // wires: four straight runs + corner joints + standoff posts
  const C4 = [[-W/2,-H/2],[W/2,-H/2],[W/2,H/2],[-W/2,H/2]];
  for (let k=0;k<4;k++){ const a=C4[k], b=C4[(k+1)%4]; const len=Math.hypot(b[0]-a[0], b[1]-a[1]);
    const w = cyl(0.06, len, wireM, a[1]===b[1] ? 'x':'z'); w.position.set((a[0]+b[0])/2, y, (a[1]+b[1])/2); scene.add(w);
    const j = new THREE.Mesh(new THREE.SphereGeometry(0.1, 20, 20), wireM); j.position.set(a[0], y, a[1]); scene.add(j);
    const post = cyl(0.05, y, wireM); post.position.set(a[0], y/2+0.15, a[1]); scene.add(post);
    const pad = cyl(0.18, 0.02, mat('#d4af37',{metalness:.7, roughness:.3})); pad.position.set(a[0], 0.16, a[1]); scene.add(pad); }

  // resistor (axial, colour bands from the actual R)
  const rx0 = -W/2+SPANS.R[0], rx1 = -W/2+SPANS.R[1], rc = (rx0+rx1)/2;
  anim.rMat = mat('#d8c39a'); const rb = cyl(0.32, rx1-rx0-0.5, anim.rMat, 'x'); rb.position.set(rc, y, -H/2); scene.add(rb);
  for (const sx of [-1,1]){ const e = new THREE.Mesh(new THREE.SphereGeometry(0.36, 30, 20), anim.rMat);
    e.scale.set(0.75,1,1); e.position.set(rc+sx*(rx1-rx0-0.5)/2, y, -H/2); e.castShadow=true; scene.add(e); }
  const bx = [-0.62,-0.32,-0.02,0.5];
  D.bands.forEach((c,k)=>{ const b = cyl(0.335, 0.13, mat(c), 'x'); b.position.set(rc+bx[k], y, -H/2); scene.add(b); });

  // inductor: copper helix on a ferrite rod
  const lx0 = -W/2+SPANS.L[0], lx1 = -W/2+SPANS.L[1], lc = (lx0+lx1)/2;
  const rod = cyl(0.26, lx1-lx0+0.1, mat('#3b3f45',{roughness:.9}), 'x'); rod.position.set(lc, y, -H/2); scene.add(rod);
  class Helix extends THREE.Curve { getPoint(u, tgt){ tgt = tgt || new THREE.Vector3(); const turns=10, a=u*turns*2*Math.PI;
    return tgt.set(lx0 + u*(lx1-lx0), y + 0.36*Math.sin(a), -H/2 + 0.36*Math.cos(a)); } }
  const coil = new THREE.Mesh(new THREE.TubeGeometry(new Helix(), 600, 0.07, 10, false), mat('#b87333',{metalness:.75, roughness:.3}));
  coil.castShadow = true; scene.add(coil);
  anim.rings = [];
  for (let k=0;k<3;k++){ const rg = new THREE.Mesh(new THREE.TorusGeometry(0.75+0.35*k, 0.025, 10, 80),
      new THREE.MeshBasicMaterial({color:'#7d3cff', transparent:true, opacity:0}));
    rg.rotation.y = Math.PI/2; rg.position.set(lc, y, -H/2); scene.add(rg); anim.rings.push(rg); }

  // capacitor (axial electrolytic, blue sleeve)
  const cz0 = -H/2+(SPANS.C[0]-W), cz1 = -H/2+(SPANS.C[1]-W), ccz=(cz0+cz1)/2;
  anim.cMat = mat('#2f5fa8'); const cb = cyl(0.44, cz1-cz0, anim.cMat, 'z'); cb.position.set(W/2, y, ccz); scene.add(cb);
  const stripe = cyl(0.445, (cz1-cz0)*0.3, mat('#dfe7f3'), 'z'); stripe.position.set(W/2, y, cz1-(cz1-cz0)*0.15); scene.add(stripe);
  for (const zz of [cz0, cz1]){ const cap = cyl(0.42, 0.04, mat('#c0c4c9',{metalness:.8, roughness:.25}), 'z'); cap.position.set(W/2, y, zz); scene.add(cap); }

  // battery (cell along z, + terminal towards the top edge)
  const vz0 = H/2-(SPANS.V[1]-2*W-H), vz1 = H/2-(SPANS.V[0]-2*W-H), vcz=(vz0+vz1)/2;
  const bat = cyl(0.46, vz1-vz0-0.2, mat('#202326',{roughness:.6}), 'z'); bat.position.set(-W/2, y, vcz); scene.add(bat);
  const band = cyl(0.465, 0.5, mat('#d9822b'), 'z'); band.position.set(-W/2, y, vz0+0.45); scene.add(band);
  const nub = cyl(0.16, 0.2, mat('#c0c4c9',{metalness:.85, roughness:.2}), 'z'); nub.position.set(-W/2, y, vz0); scene.add(nub);

  // silkscreen labels on the board
  silk('R1', rc-1.6, -H/2-0.8); silk('L1', lc+1.6, -H/2-0.8); silk('C1', W/2+1.05, ccz-1.0); silk('V1', -W/2-1.05, vcz); silk('+', -W/2+0.75, vz0+0.05, 0.9);

  // voltage bars (KVL): stand behind each element
  function vbar(x, z, color){ const g = new THREE.Mesh(new THREE.BoxGeometry(0.34,1,0.34), mat(color,{transparent:true, opacity:.85}));
    g.position.set(x, 0.15, z); g.castShadow = true; scene.add(g); return g; }
  anim.bars = { R: vbar(rc, -H/2-1.3, '#c0392b'), L: vbar(lc, -H/2-1.3, '#b87333'), C: vbar(W/2+1.3, ccz+1.1, '#2f5fa8') };

  // direction arrows on the wires (flip when the current reverses)
  anim.wireM = wireM;
  anim.arrows = [];
  const up = new THREE.Vector3(0,1,0);
  for (const sa of [0.7, 4.1, 7.4, 9.0, 12.1, 14.5, 17.0, 19.5, 21.7, 25.3]) {
    const a0 = pathXY(sa), a1 = pathXY(sa+0.01);
    const dir = new THREE.Vector3(a1[0]-a0[0], 0, a1[1]-a0[1]).normalize();
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.15, 0.36, 18),
      new THREE.MeshStandardMaterial({color:'#ff8c00', emissive:'#ff6a00', emissiveIntensity:.5, transparent:true, opacity:0}));
    cone.position.set(a0[0], y, a0[1]);
    cone.userData.qf = new THREE.Quaternion().setFromUnitVectors(up, dir);
    cone.userData.qb = new THREE.Quaternion().setFromUnitVectors(up, dir.clone().negate());
    scene.add(cone); anim.arrows.push(cone);
  }
  // charge-level sleeve on the capacitor (grows as q rises; orange above the final charge)
  anim.capLen = cz1-cz0; anim.cz0 = cz0;
  anim.sleeveMat = new THREE.MeshStandardMaterial({color:'#38bdf8', emissive:'#0ea5e9', emissiveIntensity:.45, transparent:true, opacity:.9});
  anim.sleeve = cyl(0.462, anim.capLen, anim.sleeveMat, 'z'); anim.sleeve.position.set(W/2, y, ccz); scene.add(anim.sleeve);

  // charge dots
  anim.dotGeo = new THREE.SphereGeometry(0.085, 14, 14);
  anim.dotMat = new THREE.MeshStandardMaterial({color:'#ffc400', emissive:'#ff9f00', emissiveIntensity:.6});
  anim.dots = dots.map(()=>{ const m = new THREE.Mesh(anim.dotGeo, anim.dotMat); scene.add(m); return m; });

  // anchors for HTML labels
  lbl3.V = new THREE.Vector3(-W/2, y+0.9, vcz); lbl3.R = new THREE.Vector3(rc, y+0.8, -H/2);
  lbl3.L = new THREE.Vector3(lc, y+1.25, -H/2); lbl3.C = new THREE.Vector3(W/2, y+0.9, ccz);
}

// ---------- labels (HTML overlays) ----------
const L = {};
for (const k of ['V','R','L','C']) { const d = document.createElement('div'); $('lbls').appendChild(d); L[k]=d; }

// ---------- orbit controls (drag / wheel / touch) ----------
(function(){ let drag=false, px=0, py=0; const el=$('view');
  el.addEventListener('pointerdown', e=>{ drag=true; px=e.clientX; py=e.clientY; el.setPointerCapture(e.pointerId); });
  el.addEventListener('pointermove', e=>{ if(!drag||view!=='3d') return; cam.th -= (e.clientX-px)*0.008; cam.ph = Math.min(1.45, Math.max(0.15, cam.ph-(e.clientY-py)*0.008)); px=e.clientX; py=e.clientY; });
  el.addEventListener('pointerup', ()=>drag=false);
  el.addEventListener('wheel', e=>{ if(view!=='3d') return; e.preventDefault(); cam.r = Math.min(30, Math.max(6, cam.r*(1+Math.sign(e.deltaY)*0.08))); }, {passive:false});
})();

// ---------- 2D schematic ----------
const c2 = $('c2'), g2 = c2.getContext('2d');
function draw2D(st){
  const w = c2.clientWidth, h = c2.clientHeight, dpr = window.devicePixelRatio||1;
  if (c2.width !== Math.round(w*dpr)) { c2.width = Math.round(w*dpr); c2.height = Math.round(h*dpr); }
  g2.setTransform(dpr,0,0,dpr,0,0); g2.fillStyle='#ffffff'; g2.fillRect(0,0,w,h);
  const sc = Math.min((w-280)/W, (h-120)/H), ox = w/2-10, oy = h/2+8;
  const P = (x,y)=>[ox+x*sc, oy+y*sc];
  const ink='#1f2933'; g2.lineCap='round'; g2.lineJoin='round';
  // wires with gaps for the elements
  const magW = Math.min(1, Math.abs(st.i)/iMax);
  g2.strokeStyle = $('fld').checked ? 'rgb('+Math.round(31+200*magW)+','+Math.round(41+90*magW)+','+Math.round(51-40*magW)+')' : ink;
  g2.lineWidth = 2.2 + ($('fld').checked ? 2.2*magW : 0);
  const seg=(s0,s1)=>{ g2.beginPath(); const N2=40; for(let k=0;k<=N2;k++){ const s=s0+(s1-s0)*k/N2; const p=P(...pathXY(s)); k?g2.lineTo(...p):g2.moveTo(...p);} g2.stroke(); };
  const gaps=[[0,SPANS.R[0]],[SPANS.R[1],SPANS.L[0]],[SPANS.L[1],SPANS.C[0]],[SPANS.C[1],SPANS.V[0]],[SPANS.V[1],PER]];
  gaps.forEach(g=>seg(g[0],g[1]));
  const heat = pMax>0 ? Math.min(1, st.pr/pMax) : 0;
  // resistor zigzag (colour shows heating)
  const [rxa, rya] = P(...pathXY(SPANS.R[0])), [rxb] = P(...pathXY(SPANS.R[1]));
  g2.strokeStyle = 'rgb('+Math.round(31+190*heat)+','+Math.round(41-10*heat)+','+Math.round(51-20*heat)+')'; g2.lineWidth=2.6+2*heat;
  g2.beginPath(); g2.moveTo(rxa,rya); const nz=8; for(let k=0;k<nz;k++){ g2.lineTo(rxa+(rxb-rxa)*(k+.5)/nz, rya+(k%2?9:-9)); } g2.lineTo(rxb,rya); g2.stroke();
  // inductor arcs (colour shows |i|)
  const [lxa, lya] = P(...pathXY(SPANS.L[0])), [lxb] = P(...pathXY(SPANS.L[1]));
  const mag = Math.min(1, Math.abs(st.i)/iMax);
  g2.strokeStyle = 'rgb('+Math.round(31+94*mag)+','+Math.round(41+19*mag)+','+Math.round(51+204*mag)+')'; g2.lineWidth=2.6;
  const nl=4, rr=(lxb-lxa)/(2*nl); g2.beginPath(); for(let k=0;k<nl;k++){ g2.arc(lxa+rr*(2*k+1), lya, rr, Math.PI, 0); } g2.stroke();
  // capacitor plates + charge signs
  const [cx, cya] = P(...pathXY(SPANS.C[0])), [, cyb] = P(...pathXY(SPANS.C[1]));
  g2.strokeStyle=ink; g2.lineWidth=3.2; g2.beginPath(); g2.moveTo(cx-24,cya); g2.lineTo(cx+24,cya); g2.moveTo(cx-24,cyb); g2.lineTo(cx+24,cyb); g2.stroke();
  const nq = Math.round(Math.min(1, Math.abs(st.vc)/vMax)*6);
  g2.font='bold 12px Arial'; g2.textAlign='center';
  for (let k=0;k<nq;k++){ const xx = cx-20+k*8; g2.fillStyle='#c0392b'; g2.fillText(st.vc>=0?'+':'−', xx, cya-5); g2.fillStyle='#1f4e79'; g2.fillText(st.vc>=0?'−':'+', xx, cyb+13); }
  // battery (long plate = +)
  const [bx, bya] = P(...pathXY(SPANS.V[0])), [, byb] = P(...pathXY(SPANS.V[1]));
  const bm = (bya+byb)/2; g2.strokeStyle=ink; g2.lineWidth=3; g2.beginPath(); g2.moveTo(bx-22,bm-8); g2.lineTo(bx+22,bm-8); g2.stroke();
  g2.lineWidth=5; g2.beginPath(); g2.moveTo(bx-12,bm+8); g2.lineTo(bx+12,bm+8); g2.stroke();
  g2.beginPath(); g2.lineWidth=2.2; g2.moveTo(bx,bya); g2.lineTo(bx,bm-8); g2.moveTo(bx,bm+8); g2.lineTo(bx,byb); g2.stroke();
  g2.fillStyle='#c0392b'; g2.font='bold 15px Arial'; g2.fillText('+', bx+30, bm-6);
  // labels
  g2.fillStyle=ink; g2.font='13px Segoe UI, Arial';
  if ($('lab').checked){
    g2.textAlign='center'; g2.fillText('R = '+D.labels.R, (rxa+rxb)/2, rya-30); g2.fillText('L = '+D.labels.L, (lxa+lxb)/2, lya-30);
    g2.fillStyle='#1f4e79'; g2.fillText('V_R = '+fmt(st.vr,'V'), (rxa+rxb)/2, rya+32); g2.fillText('V_L = '+fmt(st.vl,'V'), (lxa+lxb)/2, lya+32);
    g2.textAlign='left'; g2.fillStyle=ink; g2.fillText('C = '+D.labels.C, cx+36, (cya+cyb)/2-6);
    g2.fillStyle='#1f4e79'; g2.fillText('V_C = '+fmt(st.vc,'V'), cx+36, (cya+cyb)/2+12);
    g2.textAlign='right'; g2.fillStyle=ink; g2.fillText('Vs = '+D.labels.Vs, bx-34, bm+4);
  }
  // current arrow + value
  const [ax, ay] = P(-W/2+0.5, -H/2); g2.strokeStyle='#d35400'; g2.fillStyle='#d35400'; g2.lineWidth=2;
  const dir = st.i>=0?1:-1; g2.beginPath(); g2.moveTo(ax-dir*16, ay-16); g2.lineTo(ax+dir*16, ay-16); g2.stroke();
  g2.beginPath(); g2.moveTo(ax+dir*22, ay-16); g2.lineTo(ax+dir*12, ay-21); g2.lineTo(ax+dir*12, ay-11); g2.fill();
  g2.textAlign='left'; g2.font='italic 13px Segoe UI, Arial'; g2.fillText('i = '+fmt(st.i,'A'), ax-18, ay-28);
  // voltage bars (KVL) under the circuit
  // capacitor charge level (bar beside the plates; orange above the final charge)
  { const qf2 = D.C*D.Vs!==0 ? st.q/(D.C*D.Vs) : 0, hb = Math.abs(cyb-cya)+40, x0 = cx+130, y0 = (cya+cyb)/2+hb/2;
    g2.strokeStyle='#9aa5b1'; g2.lineWidth=1; g2.strokeRect(x0, y0-hb, 14, hb);
    g2.fillStyle = qf2 > 1.0005 ? '#f59e0b' : '#38bdf8'; const f = Math.min(1.25, Math.max(0, qf2));
    g2.fillRect(x0+1, y0-hb*Math.min(f,1), 12, hb*Math.min(f,1));
    g2.fillStyle=ink; g2.font='11px Segoe UI, Arial'; g2.textAlign='center'; g2.fillText((100*qf2).toFixed(0)+'%', x0+7, y0+13); }
  if ($('bars').value !== 'off'){
    // drawn inside the loop: one bar per element, same scale, so the bars visibly add up to Vs
    const em = $('bars').value === 'e';
    const base = oy+0.18*H*sc, bw=40, amp=0.36*H*sc;
    const items = em ? [['W_R heat',st.wr,'#c0392b'],['W_L',st.wl,'#b87333'],['W_C',st.wc,'#2f5fa8'],['supplied',st.wr+st.wl+st.wc,'#7b8794']]
                     : [['V_R',st.vr,'#c0392b'],['V_L',st.vl,'#b87333'],['V_C',st.vc,'#2f5fa8'],['Vs',D.Vs,'#7b8794']];
    const scl2 = em ? wTot : vMax;
    g2.font='12px Segoe UI, Arial'; g2.textAlign='center'; g2.strokeStyle='#9aa5b1'; g2.lineWidth=1;
    g2.beginPath(); g2.moveTo(ox-170, base); g2.lineTo(ox+170, base); g2.stroke();
    g2.fillStyle='#52606d'; g2.fillText(em ? 'Energy: stored in L and C, turned into heat in R (same scale)' : 'Voltage across each element (same scale)', ox, base-amp-14);
    items.forEach((it,k)=>{ const x = ox-120+k*80, hgt = it[1]/scl2*amp; g2.fillStyle=it[2]; g2.globalAlpha = k===3?0.45:1;
      g2.fillRect(x-bw/2, base-Math.max(hgt,0), bw, Math.abs(hgt)); g2.globalAlpha=1; g2.fillStyle=ink; g2.fillText(it[0], x, base+15); });
  }
  // charge dots
  g2.fillStyle='#f0a500';
  for (const s of dots){ if (inComp(((s%PER)+PER)%PER)) continue; const p = P(...pathXY(s)); g2.beginPath(); g2.arc(p[0], p[1], 3.6, 0, 2*Math.PI); g2.fill(); }
  g2.fillStyle='#52606d'; g2.font='12px Segoe UI, Arial'; g2.textAlign='left'; g2.fillText('t = '+st.t.toFixed(4)+' s   ('+D.source+')', 12, 20);
}

// ---------- mini chart ----------
const mini = $('mini'), gm = mini.getContext('2d');
(function(){ const dpr = window.devicePixelRatio||1; mini.width=268*dpr; mini.height=150*dpr; gm.scale(dpr,dpr); })();
const vcMin = Math.min(0, ...D.vc), vcMaxP = Math.max(...D.vc, 1e-12), iMinP = Math.min(0, ...D.i), iMaxP = Math.max(...D.i, 1e-12);
function drawMini(t){
  const w=268, h=150, l=6, r=6, tp=8, b=10; gm.clearRect(0,0,w,h);
  gm.strokeStyle='#e4e7eb'; gm.lineWidth=1; for (let k=0;k<=4;k++){ const yy=tp+(h-tp-b)*k/4; gm.beginPath(); gm.moveTo(l,yy); gm.lineTo(w-r,yy); gm.stroke(); }
  const X = tt => l+(w-l-r)*tt/T, Yv = v => tp+(h-tp-b)*(1-(v-vcMin)/(vcMaxP-vcMin||1)), Yi = v => tp+(h-tp-b)*(1-(v-iMinP)/(iMaxP-iMinP||1));
  gm.lineWidth=1.8; gm.strokeStyle='#1f4e79'; gm.beginPath(); D.t.forEach((tt,k)=>{ k?gm.lineTo(X(tt),Yv(D.vc[k])):gm.moveTo(X(tt),Yv(D.vc[k])); }); gm.stroke();
  gm.strokeStyle='#d35400'; gm.beginPath(); D.t.forEach((tt,k)=>{ k?gm.lineTo(X(tt),Yi(D.i[k])):gm.moveTo(X(tt),Yi(D.i[k])); }); gm.stroke();
  gm.strokeStyle='#111'; gm.lineWidth=1; gm.setLineDash([3,3]); gm.beginPath(); gm.moveTo(X(t),tp); gm.lineTo(X(t),h-b); gm.stroke(); gm.setLineDash([]);
  gm.fillStyle='#1f4e79'; gm.beginPath(); gm.arc(X(t), Yv(sample(D.vc,t)), 3.5, 0, 2*Math.PI); gm.fill();
  gm.fillStyle='#d35400'; gm.beginPath(); gm.arc(X(t), Yi(sample(D.i,t)), 3.5, 0, 2*Math.PI); gm.fill();
}
mini.addEventListener('click', e=>{ const rct=mini.getBoundingClientRect(); tNow = Math.min(T, Math.max(0, (e.clientX-rct.left-6)/(268-12)*T)); });

// ---------- UI wiring ----------
function setView(v){ view = (v==='3d' && has3D) ? '3d' : '2d';
  $('c3').style.display = view==='3d'?'block':'none'; $('c2').style.display = view==='2d'?'block':'none';
  $('b3d').classList.toggle('on', view==='3d'); $('b2d').classList.toggle('on', view==='2d'); $('rv').disabled = view!=='3d';
  for (const k in L) L[k].style.display = 'none'; }
$('b3d').onclick = ()=>setView('3d'); $('b2d').onclick = ()=>setView('2d');
if (!has3D) { $('b3d').disabled = true; $('b3d').title = 'WebGL is not available in this browser'; }
$('play').onclick = ()=>{ playing = !playing; if (playing && tNow >= T) tNow = 0; $('play').textContent = playing ? 'Pause' : 'Play'; };
$('spd').onchange = e => speed = parseFloat(e.target.value);
$('rv').onclick = ()=>{ cam.th=0; cam.ph=0.88; cam.r=13.4; };
$('ts').oninput = e => { tNow = e.target.value/1000*T; };
setView(view);

// ---------- plain-language description of the current instant ----------
function phaseText(st, frac){
  const sg = Math.sign(D.Vs)||1, i = st.i*sg, vl = st.vl*sg;
  if (st.t < T*0.002) return 'Switch just closed. No current yet and the capacitor is empty; the inductor opposes the sudden change in current.';
  if (Math.abs(st.i) < 0.01*iMax && Math.abs(frac-1) < 0.02) return '<b>Steady state.</b> The capacitor is charged to Vs and the current is practically zero. Half of the energy supplied is stored in C, the other half has become heat in R.';
  if (i >= 0 && vl > 0) return '<b>Current rising.</b> Charge flows onto the capacitor. The inductor builds up its magnetic field (V<sub>L</sub> &gt; 0) and stores energy.';
  if (i >= 0) return '<b>Current falling.</b> The inductor gives back its stored energy (V<sub>L</sub> &lt; 0) and keeps pushing charge onto the capacitor' + (frac > 1 ? ', now <b>beyond Vs</b>: this is the overshoot.' : '.');
  if (vl < 0) return '<b>Current reversed and growing.</b> The capacitor is ' + (frac > 1 ? 'above Vs' : 'charged') + ' and pushes charge back round the loop; the inductor stores energy again in the opposite direction.';
  return '<b>Reverse current dying away.</b> The inductor releases its energy and keeps drawing charge off the capacitor' + (frac < 1 ? ', taking v<sub>C</sub> <b>below Vs</b>: this is the undershoot.' : '.') + ' R turns part of the energy into heat on every swing.';
}

// ---------- main loop ----------
let last = performance.now();
function frame(now){
  const dt = Math.min(0.05, (now-last)/1000); last = now;
  if (playing){ tNow += dt*speed*T/PLAY_SECONDS;
    if (tNow > T){ if ($('loop').checked) tNow = 0; else { tNow = T; playing=false; $('play').textContent='Play'; } } }
  const st = { t:tNow, i:sample(D.i,tNow), q:sample(D.q,tNow), vc:sample(D.vc,tNow), vr:sample(D.vr,tNow), vl:sample(D.vl,tNow),
               pr:sample(D.pr,tNow), wc:sample(D.wc,tNow), wl:sample(D.wl,tNow), wr:sample(D.wr,tNow) };
  // dots move with the current (only while time advances)
  const v = (playing ? 1 : 0) * speed * 2.6 * st.i / iMax;
  for (let k=0;k<dots.length;k++) dots[k] += v*dt;
  // readouts
  $('ri').textContent=fmt(st.i,'A'); $('rvr').textContent=fmt(st.vr,'V'); $('rvl').textContent=fmt(st.vl,'V');
  $('rvc').textContent=fmt(st.vc,'V'); $('rq').textContent=fmt(st.q,'C'); $('rk').textContent=fmt(st.vr+st.vl+st.vc,'V');
  const qFinal = D.C*D.Vs, frac = qFinal!==0 ? st.q/qFinal : 0;
  $('rcl').textContent = (100*frac).toFixed(1)+' %'; $('rp').textContent = fmt(st.pr,'W');
  $('now').innerHTML = phaseText(st, frac);
  $('tl').textContent = st.t.toFixed(4)+' s'; if (document.activeElement !== $('ts')) $('ts').value = Math.round(tNow/T*1000);
  for (const [k,val,id] of [['c',st.wc,'ec'],['l',st.wl,'el'],['r',st.wr,'er']]) { $(id).style.width = Math.max(0, Math.min(100, val/wTot*100))+'%'; $('x'+k).textContent = val.toExponential(2); }
  drawMini(tNow);

  if (view==='3d' && has3D){
    const view3 = $('view'); const w = view3.clientWidth, h = view3.clientHeight;
    if (renderer.domElement.width !== Math.round(w*renderer.getPixelRatio())) { renderer.setSize(w, h, false); camera.aspect = w/h; camera.updateProjectionMatrix(); }
    const rr = cam.r * Math.max(1, 1.45 / camera.aspect);   // keep the whole board in view on narrow screens
    camera.position.set(rr*Math.sin(cam.ph)*Math.sin(cam.th), rr*Math.cos(cam.ph), rr*Math.sin(cam.ph)*Math.cos(cam.th));
    camera.lookAt(0, 0.3, 0);
    const fx = $('fld').checked;
    const heat = pMax>0 ? Math.min(1, st.pr/pMax) : 0;
    anim.rMat.emissive.setRGB(fx?0.9*heat:0, fx?0.25*heat:0, 0);
    const mag = Math.min(1, Math.abs(st.i)/iMax);
    anim.rings.forEach((rg,k)=>{ rg.material.opacity = fx ? mag*(0.55-0.15*k) : 0; const s = 1+0.15*mag; rg.scale.set(s,s,s); });
    const chg = Math.min(1, Math.abs(st.vc)/vMax);
    anim.cMat.emissive.setRGB(0, fx?0.15*chg:0, fx?0.55*chg:0);
    // current highlight: wires glow and arrows show direction
    anim.wireM.emissive.setRGB(fx?0.9*mag:0, fx?0.45*mag:0, 0);
    for (const c of anim.arrows){ c.visible = fx; c.material.opacity = 0.15 + 0.85*mag; c.quaternion.copy(st.i >= 0 ? c.userData.qf : c.userData.qb); }
    // capacitor charging sleeve
    const qf = D.C*D.Vs !== 0 ? st.q/(D.C*D.Vs) : 0, fr = Math.min(1, Math.max(0.001, Math.abs(qf)));
    anim.sleeve.scale.y = fr; anim.sleeve.position.z = anim.cz0 + anim.capLen*fr/2;
    anim.sleeveMat.color.set(qf > 1.0005 ? '#f59e0b' : '#38bdf8'); anim.sleeveMat.emissive.set(qf > 1.0005 ? '#d97706' : '#0ea5e9');
    const mode = $('bars').value;
    const vals = mode==='e' ? [['R',st.wr],['L',st.wl],['C',st.wc]] : [['R',st.vr],['L',st.vl],['C',st.vc]];
    const scl = mode==='e' ? wTot : vMax;
    for (const [k,val] of vals){ const b = anim.bars[k]; b.visible = mode!=='off';
      const hh = Math.max(0.02, Math.abs(val)/scl*2.2); b.scale.y = hh; b.position.y = 0.15 + hh/2; b.material.opacity = val>=0 ? .85 : .45; }
    for (let k=0;k<dots.length;k++){ const s = ((dots[k]%PER)+PER)%PER; const m = anim.dots[k]; m.visible = !inComp(s);
      const p = pathXY(s); m.position.set(p[0], 0.48, p[1]); }
    renderer.render(scene, camera);
    // HTML labels
    const showL = $('lab').checked;
    const txt = { V:'<b>V1</b> &nbsp;Vs = '+D.labels.Vs+'<br>i = '+fmt(st.i,'A'),
                  R:'<b>R1</b> = '+D.labels.R+'<br>V<sub>R</sub> = '+fmt(st.vr,'V')+'<br>heat so far '+st.wr.toExponential(2)+' J',
                  L:'<b>L1</b> = '+D.labels.L+'<br>V<sub>L</sub> = '+fmt(st.vl,'V')+'<br>stored '+st.wl.toExponential(2)+' J',
                  C:'<b>C1</b> = '+D.labels.C+'<br>V<sub>C</sub> = '+fmt(st.vc,'V')+'<br>stored '+st.wc.toExponential(2)+' J · '+(100*qf).toFixed(0)+' % charged' };
    for (const k in L){ if (!showL){ L[k].style.display='none'; continue; }
      const v3 = lbl3[k].clone().project(camera); L[k].style.display = (v3.z<1) ? 'block':'none';
      L[k].style.left = ((v3.x+1)/2*w)+'px'; L[k].style.top = ((1-v3.y)/2*h)+'px'; L[k].innerHTML = txt[k]; }
  } else { draw2D(st); }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
})();
</script></body></html>"""
