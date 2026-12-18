"""Explicit, single-use Stage 8 truth entry. Never used for reporting."""
import argparse,csv,io,datetime,hashlib
from stage8_common import (BASE,RUN,SETS,GROUPS,read,write,sha,check,
                           align,reserve,publish,np,sources)
SUPPORT={'aptos':[359,68,184,35,54],'idrid':[34,5,32,19,13]}


def now():
    return datetime.datetime.now().astimezone().isoformat()


def preflight():
    assert not (RUN/'score.lock').exists()
    assert not list(RUN.parent.glob('*/score.lock'))
    assert not list(RUN.glob('*paired*'))
    assert not (RUN/'success.json').exists()
    sources()
    seal=read(RUN/'blind.json')
    for k,v in seal.items():
        assert sha(RUN/k)==v
    origin=read(RUN/'origin.json')
    for k,v in origin['scripts'].items():
        assert sha('scripts/'+k)==v
    for k,v in origin['groups'].items():
        assert sha(k)==v
    audit=read(BASE/'pilot_import/stage4/audit.json')['splits']
    todo={}
    for ds,n in SETS.items():
        file=BASE/'pilot_import/stage3'/(ds+'_test.csv')
        assert file.is_file()
        predictions=[]
        ids=None
        for g in GROUPS:
            path=RUN/f'{ds}_{g}.npz'
            assert path.name in seal
            with np.load(path) as z:
                if ids is None:
                    ids=z['ids']
                assert np.array_equal(z['ids'],ids)
                pred=check(ids,z['p'],n)
                assert np.array_equal(pred,z['pred'])
                predictions.append(pred)
        todo[ds]=(file,audit[ds+'_test']['manifest_sha256'],ids,np.stack(predictions))
    return todo


def score():
    todo=preflight()
    review=read(RUN/'review.json')
    assert review['pass'] is True and review['blind_sha256']==sha(RUN/'blind.json')
    assert read(RUN/'authorization.json')['approved'] is True
    reserve(RUN/'score.lock',True)
    results={}
    for ds,(file,expected,ids,pred) in todo.items():
        write(RUN/(ds+'_entry.json'),dict(start=now(),expected=expected))
        blob=file.read_bytes()
        # Preserve the one authorized read locally even if parsing is interrupted.
        with (RUN/(ds+'_paired_source.bin')).open('xb') as f:
            f.write(blob)
        assert hashlib.sha256(blob).hexdigest()==expected
        rows=list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))
        y=align(ids,[(r['image_id'],int(r['grade'])) for r in rows])
        assert np.bincount(y).tolist()==SUPPORT[ds]
        px={r['image_id']:r['pixel_sha256'] for r in rows}
        with np.load(RUN/(ds+'_pixels.npz')) as z:
            assert [px[i] for i in ids]==z['hashes'].tolist()
        path=RUN/(ds+'_paired.npz')
        publish(path,truth=y,pred=pred)
        results[ds]=sha(path)
    write(RUN/'success.json',dict(end=now(),pairs=results,reads={k:1 for k in SETS}))
    print('paired once',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorized-once',action='store_true')
    if parser.parse_args().authorized_once:
        score()
    else:
        print('Preflight only',list(preflight()))
