"""Hand-written SVG of the cost-vs-quality frontier, themed through CSS variables."""

from __future__ import annotations

import math
from collections.abc import Iterator
from html import escape
from itertools import pairwise

from rag_router.eval.frontier_schemas import FrontierPoint, FrontierReport

INK = "var(--ink,#121417)"
MUTED = "var(--muted,#555b63)"
LINE = "var(--line,#e3e5e8)"
PAPER = "var(--paper,#ffffff)"

WIDTH, HEIGHT = 760, 540
LEFT, RIGHT, TOP, BOTTOM = 64, 726, 104, 480
CHAR_WIDTH = 6.6  # Average for the bold 12px label font
LABEL_HEIGHT = 14

# strategy -> (legend name, colour, shape). Colours reach 3:1 on both white and #0e0f12; shapes
# back them up for colour-blind readers.
SERIES = {
    "fixed": ("Fixed tier", MUTED, "square"),
    "router-v1-rules": ("Router v1", "#b87a00", "diamond"),
    "router-v2-query-ml": ("Router v2", "#2f7fe0", "triangle"),
    "router-v3-rag-aware": ("Router v3", "#0a9b6b", "pentagon"),
    "cascade": ("Cascade", "#d6409f", "circle"),
}
POLYGONS = {"square": (4, 45), "diamond": (4, 0), "triangle": (3, 0), "pentagon": (5, 0)}

XY = tuple[float, float]
Box = tuple[float, float, float, float]


def _nice_step(span: float, target: int) -> float:
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    return next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw * 0.999)


def _ticks(low: float, high: float, target: int) -> list[float]:
    """Round numbers whose first and last values enclose the data."""
    step = _nice_step(max(high - low, 1e-9), target)
    first, last = math.floor(low / step + 1e-9), math.ceil(high / step - 1e-9)
    return [i * step for i in range(first, max(last, first + 1) + 1)]


def _dollars(ticks: list[float]) -> list[str]:
    decimals = next(
        (d for d in range(2, 10) if all(abs(round(t, d) - t) < 1e-12 for t in ticks)), 10
    )
    return [f"${t:.{decimals}f}" for t in ticks]


def _marker(shape: str, x: float, y: float, r: float, attrs: str, inner: str = "") -> str:
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {attrs}>{inner}</circle>'
    sides, turn = POLYGONS[shape]
    r *= 1.2  # Polygons look smaller than a circle of the same radius
    corners = " ".join(
        f"{x + r * math.sin(a):.1f},{y - r * math.cos(a):.1f}"
        for a in (math.radians(turn + 360 * i / sides) for i in range(sides))
    )
    return f'<polygon points="{corners}" {attrs}>{inner}</polygon>'


def _text(x: float, y: float, text: str, *, fill: str = MUTED, attrs: str = "") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" {attrs}>{escape(text)}</text>'


def _along(path: list[XY], gap: float = 6.0) -> Iterator[XY]:
    """Evenly spaced positions on a polyline, so that labels can keep off it."""
    for (x0, y0), (x1, y1) in pairwise(path):
        steps = max(1, int(math.dist((x0, y0), (x1, y1)) / gap))
        for i in range(steps + 1):
            yield x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _leader(anchor: XY, box: Box) -> list[XY]:
    """Straight connector from a marker to the nearest edge of its label."""
    end = min(max(anchor[0], box[0]), box[2]), min(max(anchor[1], box[1]), box[3])
    return [anchor, end]


def _place_labels(labels: list[tuple[XY, str]], lines: list[XY]) -> list[tuple[XY, Box, str]]:
    """Greedy (anchor, text box, text) placement in the emptiest spot near each marker."""
    markers = [(x - 9, y - 9, x + 9, y + 9) for (x, y), _ in labels]
    placed: list[tuple[XY, Box, str]] = []
    for i, ((x, y), text) in enumerate(labels):
        half = len(text) * CHAR_WIDTH / 2
        options: list[tuple[float, Box]] = []
        for distance in (0, 14, 28, 44, 62):
            for dx, dy in ((1, 0), (-1, 0), (0, -1), (0, 1), (1, -1), (-1, -1), (1, 1), (-1, 1)):
                if distance and not dy:
                    continue  # A level leader would look like part of a sweep line
                cx = x + dx * (half + 12 + distance)
                cy = y + dy * (17 + distance)
                box = (cx - half, cy - LABEL_HEIGHT / 2, cx + half, cy + LABEL_HEIGHT / 2)
                outside = box[0] < LEFT + 2 or box[2] > RIGHT or box[1] < TOP or box[3] > BOTTOM - 2
                others = markers[:i] + markers[i + 1 :]
                blocks = [*others, *(b for _, b, _ in placed)]
                leader = [(px, py, px, py) for px, py in _along(_leader((x, y), box))]
                penalty = (
                    distance / 6
                    + 1000 * outside
                    + 100 * sum(_overlap(box, b) for b in [markers[i], *blocks])
                    + 40 * sum(any(_overlap(p, b) for p in leader) for b in blocks)
                    + 3 * sum(_overlap(box, (px, py, px, py)) for px, py in lines)
                )
                options.append((penalty, box))
        placed.append(((x, y), min(options, key=lambda o: o[0])[1], text))
    return placed


def _legend(strategies: list[str]) -> list[str]:
    out = []
    x, y = float(LEFT), 74.0
    entries = [SERIES[s] for s in strategies]
    for name, colour, shape in [*entries, ("Pareto frontier", INK, "")]:
        width = 20 + len(name) * CHAR_WIDTH + 16
        if x + width > WIDTH:
            x, y = float(LEFT), y + 20
        if shape:
            out.append(_marker(shape, x + 7, y - 4, 5, f'fill="{colour}"'))
        else:
            out.append(
                f'<path d="M{x - 1:.1f} {y - 1:.1f}h8v-7h8" fill="none" stroke="{colour}" '
                'stroke-width="1.5" stroke-dasharray="4 2"/>'
            )
        out.append(_text(x + 20, y, name))
        x += width
    return out


def _step_path(corners: list[XY]) -> list[XY]:
    """Hold each pass rate until the budget reaches the next frontier point."""
    path = corners[:1]
    for x, y in corners[1:]:
        path += [(x, path[-1][1]), (x, y)]
    return path


def render_svg(report: FrontierReport) -> str:
    points = report.points
    rates = [p.pass_rate for p in points]
    x_ticks = _ticks(0.0, max(p.cost_per_query_usd for p in points) * 1.02, 6)
    y_ticks = _ticks(max(0.0, min(rates) - 0.02), min(1.0, max(rates) + 0.02), 6)

    def at(p: FrontierPoint) -> XY:
        x_share = p.cost_per_query_usd / x_ticks[-1]
        y_share = (p.pass_rate - y_ticks[0]) / (y_ticks[-1] - y_ticks[0])
        return LEFT + x_share * (RIGHT - LEFT), BOTTOM - y_share * (BOTTOM - TOP)

    count = f"{report.test_queries_labeled} of {report.test_queries_total} test queries"
    subtitle = f"{count}. Lines sweep a threshold; large markers were set without test data."
    desc = (
        f"Pass rate against cost per query in US dollars on {count}. "
        + " ".join(
            f"{p.label}: {p.pass_rate:.1%} at ${p.cost_per_query_usd:.6f}."
            for p in points
            if p.tuned or p.threshold is None
        )
    )
    title = accessible_title = "Cost vs quality by routing strategy"
    if report.dry_run:
        accessible_title += " (simulated)"
        desc = f"Dry run with simulated answers and scores. {desc}"

    root = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="100%" '
        'role="img" aria-labelledby="frontier-title frontier-desc" font-size="12" '
        'font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">'
    )
    out = [
        root,
        f'<title id="frontier-title">{escape(accessible_title)}</title>',
        f'<desc id="frontier-desc">{escape(desc)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{PAPER}"/>',
        _text(LEFT, 28, title, fill=INK, attrs='font-size="17" font-weight="600"'),
        _text(LEFT, 48, subtitle),
    ]
    if report.dry_run:
        warning = "SIMULATED DRY RUN: do not cite these numbers"
        out.append(
            _text(RIGHT, 28, warning, fill=INK, attrs='text-anchor="end" font-weight="600"')
        )

    for tick in y_ticks:
        y = BOTTOM - (tick - y_ticks[0]) / (y_ticks[-1] - y_ticks[0]) * (BOTTOM - TOP)
        out.append(f'<path d="M{LEFT} {y:.1f}H{RIGHT}" stroke="{LINE}"/>')
        percent = f"{tick * 100:.1f}".removesuffix(".0")
        out.append(_text(LEFT - 8, y + 4, f"{percent}%", attrs='text-anchor="end"'))
    for tick, name in zip(x_ticks, _dollars(x_ticks), strict=True):
        x = LEFT + tick / x_ticks[-1] * (RIGHT - LEFT)
        out.append(f'<path d="M{x:.1f} {BOTTOM}v5" stroke="{MUTED}"/>')
        out.append(_text(x, BOTTOM + 19, name, attrs='text-anchor="middle"'))
    out.append(f'<path d="M{LEFT} {BOTTOM}H{RIGHT}" stroke="{MUTED}"/>')
    out.append(
        _text((LEFT + RIGHT) / 2, HEIGHT - 16, "Cost per query (USD)", attrs='text-anchor="middle"')
    )
    middle = (TOP + BOTTOM) / 2
    turn = f'text-anchor="middle" transform="rotate(-90 16 {middle:.0f})"'
    out.append(_text(16, middle, "Pass rate", attrs=turn))
    out += _legend([s for s in SERIES if any(p.strategy == s for p in points)])

    # Ties share a position, so the set keeps the step line free of repeats
    frontier = _step_path(
        sorted({at(p) for p in points if p.on_frontier}, key=lambda xy: (xy[0], -xy[1]))
    )
    obstacles = list(_along(frontier))
    large: list[str] = []
    for strategy, (_, colour, shape) in SERIES.items():
        series = [p for p in points if p.strategy == strategy]
        swept = [p for p in series if p.threshold is not None]
        if swept:
            route = [at(p) for p in swept]
            obstacles += _along(route)
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in route)
            out.append(
                f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2" '
                'stroke-linejoin="round" stroke-linecap="round"/>'
            )
        for p in series:
            tip = (
                f"<title>{escape(p.label)}: {p.pass_rate:.1%} pass rate, "
                f"${p.cost_per_query_usd:.6f} per query</title>"
            )
            if p.tuned or p.threshold is None:
                attrs = f'fill="{colour}" stroke="{PAPER}" stroke-width="2"'
                large.append(_marker(shape, *at(p), 7.5, attrs, tip))
            else:
                out.append(_marker(shape, *at(p), 3, f'fill="{colour}"', tip))

    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in frontier)
    out.append(
        f'<polyline points="{path}" fill="none" stroke="{INK}" stroke-width="1.5" '
        'stroke-dasharray="6 4"/>'
    )

    labels = [(at(p), p.label) for p in points if p.tuned or p.threshold is None]
    placed = _place_labels(labels, obstacles)
    for anchor, box, _ in placed:
        (x0, y0), (x1, y1) = _leader(anchor, box)
        if math.dist((x0, y0), (x1, y1)) >= 20:
            out.append(f'<path d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}" stroke="{MUTED}"/>')
    out += large
    halo = (
        f'text-anchor="middle" font-weight="600" stroke="{PAPER}" stroke-width="4" '
        'stroke-linejoin="round" paint-order="stroke"'
    )
    out += [
        _text((box[0] + box[2]) / 2, box[3] - 3, text, fill=INK, attrs=halo)
        for _, box, text in placed
    ]
    return "\n".join([*out, "</svg>"]) + "\n"
