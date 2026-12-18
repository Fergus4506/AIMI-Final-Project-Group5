"""Rebuild the supplemental QWK figure solely from Stage 7 aggregate tables."""
import csv
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[1] / "reports/aptos_linear_probe"
src = root / "stage7/run01"
out = root / "stage7_supplement"
out.mkdir(exist_ok=True)


def rows(name):
    with (src / f"val_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("A0", "T5"):
                yield r


def key(r):
    return int(r["budget"]), r["method"], int(r["seed"])


cells = {}
for r in rows("confusion"):
    k = key(r)
    pos = int(r["actual"]), int(r["predicted"])
    matrix = cells.setdefault(k, {})
    assert pos not in matrix and int(r["count"]) >= 0
    matrix[pos] = int(r["count"])

values = {}
for r in rows("metrics"):
    k = key(r)
    cm = cells[k]
    grades = range(5)
    a = [sum(cm[i, j] for j in grades) for i in grades]
    b = [sum(cm[i, j] for i in grades) for j in grades]
    assert len(cm) == 25 and a == [216, 40, 111, 21, 33] and k not in values
    obs = sum((i-j)**2 * v for (i, j), v in cm.items())
    exp = sum((i-j)**2 * a[i] * b[j] for i, j in cm)
    q = 1 - sum(a) * obs / exp
    assert abs(q - float(r["qwk"])) < 1e-12
    values[k] = q

budgets = [5, 10, 20, 40, 100]
counts = [119, 238, 476, 953, 2383]
curves = {}
for r in rows("curve"):
    if r["metric"] == "qwk":
        p, m = int(r["budget"]), r["method"]
        seeds = [17] if (p, m) == (100, "A0") else [17, 42, 2026]
        v = mean(values[p, m, s] for s in seeds)
        assert len(seeds) == int(r["n"]) and abs(v-float(r["mean"])) < 1e-12
        curves[p, m] = v
assert len(values) == len(cells) == 28 and len(curves) == 10
with (out / "val_qwk.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["budget_pct", "labels", "A0_n", "A0_QWK", "T5_n", "T5_QWK",
                "T5_minus_A0", "T5_minus_full_A0"])
    for p, n in zip(budgets, counts):
        lp, t5 = curves[p, "A0"], curves[p, "T5"]
        w.writerow([p, n, 1 if p == 100 else 3, lp, 3, t5, t5-lp, t5-curves[100, "A0"]])

S = 3
img = Image.new("RGB", (1000*S, 610*S), "white")
d = ImageDraw.Draw(img)
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 610" width="1000" height="610">',
       '<rect width="100%" height="100%" fill="white"/>']
ink, green, blue, gray, rust = "#142F45", "#00766C", "#355A99", "#506577", "#A54921"


def label(x, y, text, size=16, color=ink, bold=False, anchor="middle"):
    font = ImageFont.truetype("C:/Windows/Fonts/msjh" + ("bd" if bold else "") + ".ttc", size*S)
    d.text((x*S, y*S), text, font=font, fill=color, anchor={"start":"lm","middle":"mm","end":"rm"}[anchor])
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" '
               f'font-family="Microsoft JhengHei, Noto Sans CJK TC, sans-serif" font-size="{size}" '
               f'font-weight="{700 if bold else 400}" fill="{color}">{escape(text)}</text>')


def line(x, y, u, v, color, width=1):
    d.line((x*S, y*S, u*S, v*S), color, width*S)
    svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{width}"/>')


def dot(x, y, color, circle):
    bounds = ((x-6)*S, (y-6)*S, (x+6)*S, (y+6)*S)
    (d.ellipse if circle else d.rectangle)(bounds, fill=color, outline="white", width=S)
    shape = f'circle cx="{x}" cy="{y}" r="6"' if circle else f'rect x="{x-6}" y="{y-6}" width="12" height="12"'
    svg.append(f'<{shape} fill="{color}" stroke="white"/>')


label(40, 35, "不同訓練標註比例下的 QWK", 26, ink, True, "start")
label(960, 35, "APTOS 開發集  /  421 張", 16, gray, False, "end")
for x, m, name, col in [(60, "A0", "原始線性分類器（A0 LP）", blue),
                        (360, "T5", "研究方法（A1 + D-Count + T5）", green)]:
    line(x-15, 86, x+15, 86, col, 3)
    dot(x, 86, col, m == "T5")
    label(x+24, 86, name, 16, col, True, "start")
label(955, 86, f"– –  全標註 LP 基準  {curves[100, 'A0']:.4f}", 16, rust, True, "end")
Y = lambda q: round(460 - (q-.78)*2100, 2)
X = [145, 333, 521, 709, 897]
for tick in range(78, 95, 2):
    y = Y(tick/100)
    line(96, y, 955, y, "#DCE6ED")
    label(80, y, f"{tick/100:.2f}", 15, gray, False, "end")
base = Y(curves[100, "A0"])
for x in range(96, 950, 14):
    line(x, base, x+8, base, rust, 2)
for m, col, offset in [("A0", blue, 21), ("T5", green, -22)]:
    pts = [(x, Y(curves[p, m])) for x, p in zip(X, budgets)]
    for (x, y), (u, v) in zip(pts, pts[1:]):
        line(x, y, u, v, col, 3)
    for (x, y), p in zip(pts, budgets):
        dot(x, y, col, m == "T5")
        label(x, y+(-34 if p == 20 and m == "T5" else offset), f"{curves[p, m]:.4f}", 16, col, True)
for x, p, n in zip(X, budgets, counts):
    label(x, 484, f"{p}%", 18, ink, True)
    label(x, 509, f"{n:,} 張", 14, gray)
label(522, 541, "訓練標註比例與張數", 16, ink, True)
line(40, 562, 960, 562, "#DCE6ED")
label(500, 584, "QWK 越高代表分級越一致。各點為三個種子的平均值，全標註 LP 使用單一固定模型。", 15, gray)
img.save(out / "val_qwk.png", dpi=(300, 300))
(out / "val_qwk.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")
