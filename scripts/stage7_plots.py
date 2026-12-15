"""Render Stage 7 validation curves with per-seed observations."""
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BUDGETS = (5, 10, 20, 40, 100)
SEEDS = (17, 42, 2026)
METRICS = {
    "accuracy": ("Accuracy", "val_accuracy.png"),
    "macro_f1": ("Macro-F1", "val_macro_f1.png"),
    "recall_3": ("DR grade 3 recall", "val_dr3_recall.png"),
}
PANELS = (
    ("Frozen features and head controls", ("A0", "A1", "C-Match", "D-Mean")),
    ("D-Count decision rules", ("T0", "T2", "T2c", "T5")),
)
STYLES = {
    "A0": ("A0 LP", "#234b80"),
    "A1": ("A1 LP", "#326f53"),
    "C-Match": ("C-Match T0", "#9a541b"),
    "D-Mean": ("D-Mean T0", "#8363a5"),
    "T0": ("T0", "#465984"),
    "T2": ("T2", "#a65c24"),
    "T2c": ("T2c", "#168181"),
    "T5": ("T5 (primary)", "#9c2449"),
}
HIGHLIGHT = {"A0", "T5"}
INK = "#172941"
MUTED = "#4b6074"
GRID = "#e1e8ee"
REFERENCE = "#607186"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_metric(out, metric, means, observations):
    title, filename = METRICS[metric]
    image = Image.new("RGB", (1600, 810), "#f3f6fa")
    draw = ImageDraw.Draw(image)
    fonts = {size: ImageFont.load_default(size=size) for size in (17, 19, 21, 26, 38)}

    def label(x, y, value, size=21, fill=INK, anchor="lm", stroke_width=0):
        draw.text((x, y), value, font=fonts[size], fill=fill, anchor=anchor,
                  stroke_width=stroke_width, stroke_fill=fill)

    def dot(x, y, radius, fill, outline=None):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                     fill=fill, outline=outline, width=2)

    baseline = observations[100, 17, "A0", metric]
    values = [baseline, *[v for key, v in observations.items() if key[-1] == metric]]
    lower, upper = min(values), max(values)
    if not all(math.isfinite(v) and 0 <= v <= 100 for v in values):
        raise ValueError(f"Invalid {metric} values")
    step = 5 if upper - lower <= 27 else 10 if upper - lower <= 60 else 20
    bottom = max(0, step * math.floor((lower - 3) / step))
    top = min(100, step * math.ceil((upper + 3) / step))

    label(48, 49, f"APTOS validation | {title}", 38, stroke_width=1)
    label(48, 99, "421 validation images across five training-label budgets", 21, MUTED)
    label(1552, 100, f"Full-label A0 reference  {baseline:.2f}%", 21, REFERENCE, "rm")

    for col, (heading, methods) in enumerate(PANELS):
        card = 48 + col * 768
        draw.rounded_rectangle((card, 143, card + 736, 695), radius=19,
                               fill="white", outline="#d8e2ec", width=2)
        label(card + 26, 180, heading, 26, stroke_width=1)
        for j, method in enumerate(methods):
            caption, color = STYLES[method]
            lx = card + 28 + (j % 2) * 340
            ly = 221 + (j // 2) * 31
            draw.line((lx, ly, lx + 27, ly), fill=color,
                      width=5 if method in HIGHLIGHT else 3)
            dot(lx + 13, ly, 4, color)
            label(lx + 37, ly, caption, 19, color)

        chart_left, chart_top, chart_bottom = card + 73, 290, 615
        chart_width = 623

        def x_coord(budget):
            return chart_left + 16 + (chart_width - 32) * BUDGETS.index(budget) / 4

        def y_coord(value):
            return chart_bottom - (value - bottom) * (chart_bottom - chart_top) / (top - bottom)

        for tick in range(bottom, top + 1, step):
            yy = y_coord(tick)
            draw.line((chart_left, yy, chart_left + chart_width, yy), fill=GRID, width=2)
            label(chart_left - 12, yy, f"{tick}%", 17, MUTED, "rm")
        baseline_y = y_coord(baseline)
        for xx in range(chart_left, chart_left + chart_width, 16):
            draw.line((xx, baseline_y, min(xx + 8, chart_left + chart_width), baseline_y),
                      fill=REFERENCE, width=2)
        for budget in BUDGETS:
            label(x_coord(budget), 650, f"{budget}%", 19, MUTED, "mm")

        for j, method in enumerate(methods):
            color = STYLES[method][1]
            width = 5 if method in HIGHLIGHT else 3
            # Separate coincident observations horizontally within each budget.
            offset = (j - 1.5) * 10
            points = [(x_coord(b) + offset, y_coord(means[b, method, metric])) for b in BUDGETS]
            draw.line(points, fill=color, width=width, joint="curve")
            for budget, (x, y) in zip(BUDGETS, points):
                for k, seed in enumerate(SEEDS):
                    v = observations.get((budget, seed, method, metric))
                    if v is not None:
                        dot(x + (k - 1) * 4, y_coord(v), 3, "white", color)
                dot(x, y, 6 if method in HIGHLIGHT else 5, color, "white")

    label(48, 727, "Training labels used (%)", 21, INK, stroke_width=1)
    label(48, 765, "Lines connect means. Open dots show individual seeds. At 100%, A0 LP and A1 LP each use seed 17.",
          19, MUTED)
    path = out / filename
    temporary = path.with_suffix(".tmp")
    image.save(temporary, format="PNG")
    temporary.replace(path)
    return path


def plots(out):
    """Write the accuracy, Macro-F1 and DR grade 3 recall PNGs."""
    out = Path(out)
    means = {(int(r["budget"]), r["method"], r["metric"]): 100 * float(r["mean"])
             for r in read_csv(out / "val_curve.csv")
             if r["method"] in STYLES and r["metric"] in METRICS}
    observations = {(int(r["budget"]), int(r["seed"]), r["method"], metric):
                    100 * float(r[metric])
                    for r in read_csv(out / "val_metrics.csv") if r["method"] in STYLES
                    for metric in METRICS}
    return [plot_metric(out, metric, means, observations) for metric in METRICS]
