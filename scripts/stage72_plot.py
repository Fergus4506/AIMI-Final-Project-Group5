"""Draw paired intervals from aggregate rows only."""
import csv
import json
from pathlib import Path
from hashlib import sha256
from PIL import Image, ImageDraw, ImageFont

out = Path("reports/aptos_linear_probe/stage7_2/run01")
qa = json.loads((out/"qa.json").read_text())
assert sha256((out/"contrasts.csv").read_bytes()).hexdigest() == qa["sha256"]["contrasts.csv"]
with (out/"contrasts.csv").open(encoding="utf8") as stream:
    data = list(csv.DictReader(stream))
assert len(data) == 21
im = Image.new("RGB", (1610, 870), "#fafbf9")
draw = ImageDraw.Draw(im)
ink, faint = "#152f45", "#476177"


def label(x,y,s,size=20,color=ink,bold=False,anchor="lm"):
    font = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    draw.text((x,y),s,font=font,fill=color,anchor=anchor)


label(50,55,"Stage 7.2   /   Paired differences on the development set",38,bold=True)
label(50,108,"Three seeds   |   421 images   |   2,000 stratified resamples   |   Mean and 95% interval in percentage points",23,faint)
terms = ["Fusion on A0   (M7 - M8)", "Fusion on A1   (M6 - M4)",
         "Backbone with T2   (M4 - M8)", "Backbone with T5   (M6 - M7)",
         "Mean fusion effect", "Mean backbone effect", "Interaction   (FA1 - FA0)"]
for i,term in enumerate(terms):
    y=246+i*79
    if i in (0,2,4,6):
        draw.rectangle((36,y-37,1574,y+37), fill="#eaf1f3")
    label(52,y,term,21,bold=i==6)
for col,(metric,title) in enumerate(zip(("accuracy","macro_f1","recall_3"),
                                         ("Accuracy","Macro-F1","DR3 recall"))):
    rows = [r for r in data if r["metric"]==metric]
    assert [r["contrast"] for r in rows]==["FA0","FA1","B2","B5","F","B","I"]
    center=585+col*394
    bound=max(abs(float(r[k])) for r in rows for k in ("ci_low_pp","ci_high_pp"))
    scale=163/max(bound,.1)
    label(center,173,title,25,bold=True,anchor="mm")
    for i,r in enumerate(rows):
        y=232+i*79
        mean,lo,hi=(float(r[k]) for k in ("mean_pp","ci_low_pp","ci_high_pp"))
        color="#13685b" if i!=6 else "#994415"
        draw.line((center,y-13,center,y+13),fill="#8397a6",width=2)
        draw.line((center+lo*scale,y,center+hi*scale,y),fill=color,width=4)
        for v in (lo,hi):
            x=center+v*scale
            draw.line((x,y-6,x,y+6),fill=color,width=3)
        x=center+mean*scale
        draw.ellipse((x-7,y-7,x+7,y+7),fill=color)
        label(center,y+29,f"{mean:+.2f}   [{lo:+.2f}, {hi:+.2f}]",19,ink,anchor="mm")
label(50,816,"Vertical ticks mark zero. Each column uses its own scale. Exploratory estimates on reused validation data.",22,faint)
im.save(out/"paired_intervals.png")
