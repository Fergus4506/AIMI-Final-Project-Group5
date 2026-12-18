"""Export standalone figures from the versioned final report via Poppler."""
from pathlib import Path
import subprocess
import csv,json,hashlib
from statistics import mean

out=Path('reports/aptos_linear_probe/stage8/run01')
fig=out/'figures'
fig.mkdir(exist_ok=True)
pdf=Path('reports/DR_Research_Final_Stage8.pdf')
for name,page,top,bottom in [
        ('architecture',8,88,770),('dev_accuracy',9,166,642),
        ('build_cost',10,90,375),('ablation',11,90,345),
        ('dev_f1',12,128,397),('test_results',13,90,759),
        ('paired_ci',14,90,618),('aptos_confusion',15,90,770),
        ('idrid_confusion',16,90,770),('seed_recall',17,90,764),
        ('anonymous_cases',18,90,759),('changes',19,128,436)]:
    subprocess.run(['pdftoppm','-png','-singlefile','-f',str(page),'-l',str(page),
                    '-r','300','-x','100','-y',str(round(top*300/72)),
                    '-W','2280','-H',str(round((bottom-top)*300/72)),str(pdf),str(fig/name)],check=True)
with (out/'metrics.csv').open(encoding='utf8') as f:
    rows=list(csv.DictReader(f))
with (out/'summary.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    names=list(rows[0])[4:]
    w.writerow(['dataset','method','labels','runs']+names)
    for ds in ('aptos','idrid'):
        for m in ('M0','M1','M6'):
            rs=[r for r in rows if r['dataset']==ds and r['model'].startswith(m)]
            w.writerow([ds,m,2383 if m=='M1' else 953,len(rs)]+[mean(float(r[k]) for r in rs) for k in names])
print('Exported report figures and summary.')
