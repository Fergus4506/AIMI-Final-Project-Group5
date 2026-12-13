"""Pre-registered Stage 6.1 selective correction. No filesystem access."""
import numpy as np


def gate(m, errors, saved, harmed, other):
    n = saved + harmed + other
    common = m >= 2 and 4*m >= errors and errors > 0
    gain = (saved-harmed)/(n+2)
    return dict(M=m, errors=errors, n=n, S=saved, H=harmed, U=other, gain=gain,
                common=common, allow=common and n >= 3 and gain > 0)


def candidate(global_scores, local_scores):
    ranking = np.argsort(-global_scores, axis=1, kind="stable")
    i, j = ranking[:, 0], ranking[:, 1]
    rows = np.arange(len(i))
    gap = global_scores[rows, i]-global_scores[rows, j]
    return i, j, gap, (gap <= .20) & (local_scores.argmax(1) == j)


def learn(g, l, y):
    assert len(g) == len(l) == len(y)
    i, j, _, e = candidate(g, l)
    table = {}
    for a in range(5):
        miss = (i == a) & (y != a)
        for b in range(5):
            if a == b:
                continue
            truth = y[e & (i == a) & (j == b)]
            s, h = int((truth == b).sum()), int((truth == a).sum())
            table[f'{a}>{b}'] = gate(int((miss & (y == b)).sum()), int(miss.sum()), s, h, len(truth)-s-h)
    return table


def apply(g, l, table):
    i, j, gap, e = candidate(g, l)
    keys = [f'{a}>{b}' for a, b in zip(i, j)]
    common = np.array([table[k]['common'] for k in keys])
    allow = np.array([table[k]['allow'] for k in keys])
    reasons = np.select([gap > .20, l.argmax(1) != j, ~common,
                         np.array([table[k]['n'] < 3 for k in keys]), ~allow],
                        ['wide_gap','no_support','rare_confusion','sparse','nonpositive'], 'switch')
    return (np.where(e,j,i), np.where(e & common,j,i), np.where(e & allow,j,i),
            dict(first=i, second=j, gap=gap, eligible=e, reason=reasons))


def tests():
    assert not gate(0,0,0,0,0)['allow']
    assert not gate(1,2,1,0,2)['common']
    assert gate(2,8,2,1,0)['allow'] and not gate(2,9,2,1,0)['common']
    assert not gate(2,8,2,0,0)['allow'] and not gate(2,8,1,1,1)['allow']
    g = np.array([[.4,.2,.2,.1,.1],[.3,.3,.2,.1,.1],[.5,.2,.1,.1,.1]])
    l = np.eye(5)[[1,1,1]]
    i,j,_,e = candidate(g,l)
    assert i.tolist()==[0]*3 and j.tolist()==[1]*3 and e.tolist()==[True,True,False]
    table = learn(np.repeat(g[:1],4,axis=0),np.repeat(l[:1],4,axis=0),np.array([1,1,0,2]))
    assert table['0>1']['U']==1 and table['0>1']['allow'] and not table['1>0']['allow']
    assert apply(g,l,table)[2].tolist()==[1,1,0]
    print('PASS: boundaries, ties, directional rules, third-class errors')


if __name__ == '__main__':
    tests()
