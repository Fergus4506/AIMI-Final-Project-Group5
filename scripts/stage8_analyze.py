"""Analyze the sealed pairs, never the original labels."""
import csv
from stage8_common import (RUN,OUT,SETS,GROUPS,SEEDS,read,sha,np,
                           metrics,resample,publish)

NAMES=['accuracy','macro_f1','qwk']+[f'recall_{i}' for i in range(5)]


def main():
    success=read(RUN/'success.json')
    OUT.mkdir(parents=True,exist_ok=True)
    tables={t:[] for t in ['metrics','confusion','paired_seeds','contrasts','errors','changes','cases']}
    for ds,n in SETS.items():
        f=RUN/(ds+'_paired.npz')
        assert sha(f)==success['pairs'][ds]
        with np.load(f) as data:
            y,p=data['truth'],data['pred']
        assert p.shape==(7,n)
        idx=resample(y)
        publish(RUN/(ds+'_bootstrap.npz'),indices=idx)
        scores=[]
        for g,r in zip(GROUPS,p):
            code=5*y+r
            c=np.bincount(code,minlength=25).reshape(5,5)
            samples=np.bincount((code[idx]+25*np.arange(2000)[:,None]).ravel(),
                                minlength=50000).reshape(-1,5,5)
            vals=metrics(np.concatenate([c[None],samples]))
            scores.append(vals)
            row=dict(dataset=ds,model=g)
            tables['metrics'].append(dict(row,correct=c.trace(),n=n,**dict(zip(NAMES,vals[0]))))
            for (i,j),num in np.ndenumerate(c):
                tables['confusion'].append(dict(row,true=i,pred=j,count=num))
            tables['errors'].append(dict(row,dr32=c[3,2],dr23=c[2,3],severe=sum(abs(y-r)>=2)))
        scores=np.array(scores)
        print(ds,'counts', (p==y).sum(1))
        for j in (0,1,4):
            print(GROUPS[j],scores[j:j+(1 if not j else 3),0].mean(0).round(5))
        for ref in ('M1','M0'):
            ctrl=[0]*3 if ref=='M1' else [1,2,3]
            diff=scores[4:]-scores[ctrl]
            for a,s in enumerate(SEEDS):
                key=dict(dataset=ds,ref=ref,seed=s)
                for name,val in zip(NAMES,diff[a,0]):
                    tables['paired_seeds'].append(dict(key,metric=name,delta=val))
                good=p[4+a]==y
                old=p[ctrl[a]]==y
                both,rescue,harm,wrong=[int(mask.sum()) for mask in
                                        (good&old,good&~old,~good&old,~good&~old)]
                assert both+rescue+harm+wrong==n and rescue-harm==good.sum()-old.sum()
                tables['changes'].append(dict(key,both=both,rescue=rescue,harm=harm,wrong=wrong,
                                              all_wrong=sum(~good & (p[1+a]!=y) & (p[0]!=y))))
            avg=diff.mean(0)
            lo,hi=np.quantile(avg[1:],[.025,.975],axis=0)
            print(ref,avg[0,0],lo[0],hi[0])
            for name,val,l,h in zip(NAMES,avg[0],lo,hi):
                tables['contrasts'].append(dict(dataset=ds,ref=ref,metric=name,delta=val,low=l,high=h))
        case_numbers={}
        for kind,mask in [('3to2',(y==3)&(p[4:]==2)),('2to3',(y==2)&(p[4:]==3)),
                          ('severe',abs(p[4:]-y)>=2)]:
            for i in np.flatnonzero(mask.any(0))[:3]:
                alias=case_numbers.setdefault(i,len(case_numbers)+1)
                tables['cases'].append(dict(dataset=ds,kind=kind,case=alias,true=y[i],
                                            **dict(zip(GROUPS,p[:,i]))))
    for t,k in zip(tables,(14,350,96,32,14,12)):
        assert len(tables[t])==k
    for t,rows in tables.items():
        with (OUT/(t+'.csv')).open('w',encoding='utf8',newline='') as f:
            fields=list(rows[0]) if rows else ['dataset','kind','case','true']+GROUPS
            w=csv.DictWriter(f,fields,lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    main()
