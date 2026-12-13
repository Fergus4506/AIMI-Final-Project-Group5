"""Compare the first 100 epochs common to all paired runs."""
import csv
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from statistics import mean

root=Path(__file__).resolve().parents[1]
assert Path.cwd()==root and Path(sys.prefix).resolve()==root/'.venv'
out=root/'reports/aptos_linear_probe/stage5_1/run01'
assert out.resolve().is_relative_to(root)
with (out/'curves.csv').open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if r['lr']=='1e-4' and r['objective']=='ce' and int(r['epoch'])<=100]
image=Image.new('RGB',(1440,1030),'#f8fafc')
draw=ImageDraw.Draw(image)
ink='#15273c'
muted='#4c6076'
palette={'B2-P':'#596777','B3':'#007e79','B4':'#af4b12'}
def label(x,y,s,size=22,fill=ink,anchor='lm'):
    draw.text((x,y),str(s),font=ImageFont.load_default(size=size),fill=fill,anchor=anchor)

label(48,48,'APTOS   /   Does 20 epochs give each head enough time?',34)
label(48,97,'Validation set, 421 images    |    AdamW, lr = 0.0001    |    Mean of seeds 17, 42 and 2026',21,muted)
for i,(name,col) in enumerate(palette.items()):
    x=55+435*i
    draw.line((x,146,x+45,146),fill=col,width=6)
    label(x+60,146,{'B2-P':'B2-P   Mean pooling','B3':'B3   Shared attention','B4':'B4   Grade-specific attention'}[name],21,col)
for col,b in enumerate(('10','40')):
    x0=113+693*col
    label(x0,212,f'{b}% training labels',28)
    for j,(metric,lo,hi,title) in enumerate([('val_acc',40,90,'Accuracy (%)'),('val_f1',10,70,'Macro-F1 (%)')]):
        top=286+j*358
        label(x0,top-34,title,21,muted)
        def X(e): return x0+round(e*5.68)
        def Y(v): return top+round(250*(hi-v)/(hi-lo))
        for tick in range(lo,hi+1,10):
            y=Y(tick)
            draw.line((x0,y,X(100),y),fill='#d6e0e7',width=2)
            label(x0-12,y,tick,17,muted,'rm')
        for tick in (0,20,40,60,80,100):
            label(X(tick),top+274,tick,17,ink,'mm')
        draw.line((X(20),top,X(20),top+250),fill='#a0aec0',width=3)
        for model,color in palette.items():
            pts=[]
            for epoch in [1]+list(range(5,101,5)):
                vals=[float(r[metric])*100 for r in rows if r['model']==model and r['budget']==b and int(r['epoch'])==epoch]
                assert len(vals)==3
                pt=(X(epoch),Y(mean(vals)))
                pts.append(pt)
                if epoch in (20,100):
                    x,y=pt
                    draw.ellipse((x-5,y-5,x+5,y+5),fill=color)
            draw.line(pts,fill=color,width=4,joint='curve')
    label(x0+284,954,'Epoch',20,muted,'mm')
label(48,997,'Vertical line: original 20-epoch cutoff. Each chart shows the common 100-epoch window. Scales differ by metric.',18,muted)
image.save(out/'learning.png')
