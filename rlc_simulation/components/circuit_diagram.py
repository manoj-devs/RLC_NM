"""
circuit_diagram.py
==================
Generates a labelled Series RLC schematic as an SVG string.

The drawing is produced from the current parameters every time it is
rendered, so the component values on the schematic always match the
values used in the simulation (no static picture).
"""

from __future__ import annotations

import math

# Textbook-style palette: black ink on white, values in dark blue
NAVY = "#ffffff"      # badge fill
PANEL = "#ffffff"     # background
TEAL = "#1f2933"      # component ink
WIRE = "#1f2933"      # wires
TEXT = "#1f2933"      # component names / values
MUTED = "#1f4e79"     # voltage labels
AMBER = "#c0392b"     # source and current arrow


def si(value: float, unit: str) -> str:
    """Format a value with an SI prefix, e.g. 0.01 F -> '10 mF'."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g} {unit}"
    prefixes = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"),
                (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]
    a = abs(value)
    for factor, sym in prefixes:
        if a >= factor * 0.9995:
            return f"{value / factor:.4g} {sym}{unit}"
    return f"{value:.3g} {unit}"


def _resistor(x0: float, x1: float, y: float, amp: float = 10, teeth: int = 6) -> str:
    """Zig-zag resistor between x0 and x1 on a horizontal wire at height y."""
    lead = (x1 - x0) * 0.12
    xs, xe = x0 + lead, x1 - lead
    seg = (xe - xs) / (2 * teeth)
    pts = [f"{x0},{y}", f"{xs},{y}"]
    for k in range(2 * teeth):
        px = xs + seg * (k + 0.5)
        py = y - amp if k % 2 == 0 else y + amp
        pts.append(f"{px:.1f},{py}")
    pts += [f"{xe},{y}", f"{x1},{y}"]
    return (f'<polyline points="{" ".join(pts)}" fill="none" stroke="{TEAL}" '
            f'stroke-width="3" stroke-linejoin="round"/>')


def _inductor(x0: float, x1: float, y: float, loops: int = 4) -> str:
    """Coil drawn as a series of semicircular arcs."""
    lead = (x1 - x0) * 0.1
    xs, xe = x0 + lead, x1 - lead
    r = (xe - xs) / (2 * loops)
    d = f"M {x0} {y} L {xs} {y} "
    for k in range(loops):
        d += f"A {r:.2f} {r:.2f} 0 0 1 {xs + 2 * r * (k + 1):.2f} {y} "
    d += f"L {x1} {y}"
    return f'<path d="{d}" fill="none" stroke="{TEAL}" stroke-width="3"/>'


def _sub(x: float, y: float, main: str, sub: str, rest: str = "", size: int = 13,
         color: str = MUTED, anchor_mid: bool = True) -> str:
    """Text like V_R = R·i with a real subscript, laid out with plain text-anchor=start."""
    # Rough width estimate so the label can be centred on x without tspans.
    width = 0.6 * size * (len(main) + len(rest)) + 0.45 * size * len(sub)
    x0 = x - width / 2 if anchor_mid else x
    xs = x0 + 0.62 * size * len(main)
    xr = xs + 0.5 * size * len(sub) + 2
    return (f'<text x="{x0:.1f}" y="{y}" fill="{color}" font-size="{size}">{main}</text>'
            f'<text x="{xs:.1f}" y="{y + 4}" fill="{color}" font-size="{size - 3}">{sub}</text>'
            f'<text x="{xr:.1f}" y="{y}" fill="{color}" font-size="{size}">{rest}</text>')


def circuit_svg(Vs: float, R: float, L: float, C: float,
                classification: str | None = None, width: int = 680) -> str:
    """Return an SVG schematic of the Series RLC loop with live values."""
    W, H = 720, 345
    xl, xr, yt, yb = 150, 540, 80, 265          # loop corners
    ym = (yt + yb) / 2
    r0, r1 = 215, 315                             # resistor span on the top wire
    l0, l1 = 365, 485                             # inductor span on the top wire

    parts: list[str] = [f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="6" fill="{PANEL}" stroke="#d5dbe3"/>']
    a = parts.append

    # Wires (gaps left for the source on the left and the capacitor on the right)
    a(f'<polyline points="{xl},{ym - 14} {xl},{yt} {r0},{yt}" fill="none" stroke="{WIRE}" stroke-width="2.5"/>')
    a(f'<line x1="{r1}" y1="{yt}" x2="{l0}" y2="{yt}" stroke="{WIRE}" stroke-width="2.5"/>')
    a(f'<polyline points="{l1},{yt} {xr},{yt} {xr},{ym - 10}" fill="none" stroke="{WIRE}" stroke-width="2.5"/>')
    a(f'<polyline points="{xr},{ym + 10} {xr},{yb} {xl},{yb} {xl},{ym + 10}" fill="none" stroke="{WIRE}" stroke-width="2.5"/>')

    # DC source (battery symbol): long plate = +, short plate = -
    a(f'<line x1="{xl - 24}" y1="{ym - 14}" x2="{xl + 24}" y2="{ym - 14}" stroke="{AMBER}" stroke-width="3.5"/>')
    a(f'<line x1="{xl - 13}" y1="{ym + 10}" x2="{xl + 13}" y2="{ym + 10}" stroke="{AMBER}" stroke-width="5"/>')
    a(f'<text x="{xl + 32}" y="{ym - 20}" fill="{AMBER}" font-size="17" font-weight="700">+</text>')
    a(f'<text x="{xl + 32}" y="{ym + 22}" fill="{AMBER}" font-size="19" font-weight="700">−</text>')
    a(f'<text x="{xl - 34}" y="{ym - 2}" fill="{TEXT}" font-size="15" text-anchor="end" font-weight="600">Vs</text>')
    a(f'<text x="{xl - 34}" y="{ym + 17}" fill="{MUTED}" font-size="13" text-anchor="end">{si(Vs, "V")} DC</text>')

    # Resistor
    a(_resistor(r0, r1, yt))
    rc = (r0 + r1) / 2
    a(f'<text x="{rc}" y="{yt - 26}" fill="{TEXT}" font-size="15" text-anchor="middle" font-weight="600">R = {si(R, "Ω")}</text>')
    a(f'<text x="{r0 + 2}" y="{yt + 34}" fill="{MUTED}" font-size="14">+</text>')
    a(_sub(rc, yt + 34, "V", "R", " = R·i"))
    a(f'<text x="{r1 - 10}" y="{yt + 34}" fill="{MUTED}" font-size="16">−</text>')

    # Inductor
    a(_inductor(l0, l1, yt))
    lc = (l0 + l1) / 2
    a(f'<text x="{lc}" y="{yt - 26}" fill="{TEXT}" font-size="15" text-anchor="middle" font-weight="600">L = {si(L, "H")}</text>')
    a(f'<text x="{l0 + 2}" y="{yt + 34}" fill="{MUTED}" font-size="14">+</text>')
    a(_sub(lc, yt + 34, "V", "L", " = L·di/dt"))
    a(f'<text x="{l1 - 10}" y="{yt + 34}" fill="{MUTED}" font-size="16">−</text>')

    # Capacitor (two plates across the right wire)
    a(f'<line x1="{xr - 24}" y1="{ym - 10}" x2="{xr + 24}" y2="{ym - 10}" stroke="{TEAL}" stroke-width="3.5"/>')
    a(f'<line x1="{xr - 24}" y1="{ym + 10}" x2="{xr + 24}" y2="{ym + 10}" stroke="{TEAL}" stroke-width="3.5"/>')
    a(f'<text x="{xr - 32}" y="{ym - 16}" fill="{MUTED}" font-size="14" text-anchor="end">+</text>')
    a(f'<text x="{xr - 32}" y="{ym + 26}" fill="{MUTED}" font-size="16" text-anchor="end">−</text>')
    a(f'<text x="{xr + 34}" y="{ym - 2}" fill="{TEXT}" font-size="15" font-weight="600">C = {si(C, "F")}</text>')
    a(_sub(xr + 34, ym + 18, "V", "C", " = q/C", anchor_mid=False))

    # Current direction (clockwise: out of the + terminal, along the top wire)
    a(f'<defs><marker id="arr" markerWidth="10" markerHeight="10" refX="6" refY="5" orient="auto">'
      f'<path d="M0,0 L10,5 L0,10 z" fill="{AMBER}"/></marker></defs>')
    a(f'<line x1="{xl + 12}" y1="{yt - 14}" x2="{xl + 52}" y2="{yt - 14}" stroke="{AMBER}" stroke-width="2.5" marker-end="url(#arr)"/>')
    a(f'<text x="{xl + 32}" y="{yt - 22}" fill="{AMBER}" font-size="14" text-anchor="middle" font-style="italic">i(t)</text>')
    a(f'<line x1="{xr - 40}" y1="{yb + 16}" x2="{xr - 85}" y2="{yb + 16}" stroke="{AMBER}" stroke-width="2" marker-end="url(#arr)" opacity="0.7"/>')
    a(f'<text x="{xr - 95}" y="{yb + 21}" fill="{AMBER}" font-size="13" text-anchor="end" font-style="italic" opacity="0.8">i(t)</text>')

    # KVL caption and damping badge
    a(f'<text x="{W / 2}" y="{H - 18}" fill="{MUTED}" font-size="14" text-anchor="middle">'
      f'KVL:  Vs = R·i + L·di/dt + q/C      ·      q(0) = 0,  i(0) = 0</text>')
    if classification:
        cx = (xl + xr) / 2
        a(f'<rect x="{cx - 80}" y="{ym - 16}" width="160" height="30" rx="4" fill="#f3f5f8" stroke="#c5ced8" stroke-width="1"/>')
        a(f'<text x="{cx}" y="{ym + 4}" fill="#1f4e79" font-size="13.5" text-anchor="middle" font-weight="600">{classification}</text>')

    body = "\n".join(parts)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'style="font-family:Inter,Segoe UI,Arial,sans-serif" role="img" '
            f'aria-label="Series RLC circuit schematic">{body}</svg>')


def circuit_img_html(svg: str, max_width: int = 680) -> str:
    """Wrap the SVG in an <img> data URI.

    Embedding raw <svg> in Streamlit HTML can be stripped by its HTML sanitiser,
    which leaves an empty box. An <img> with a base64 data URI always renders.
    """
    import base64
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return (f'<img src="data:image/svg+xml;base64,{b64}" alt="Series RLC circuit schematic" '
            f'style="width:100%;max-width:{max_width}px;height:auto;border-radius:6px;display:block"/>')
