# How often would clause "M-x < 1.2 R on >=4 of 5" fail if scrambled memory truly equalled R? Counts, 40k decisions a cell.
import json, numpy as np
c=json.load(open('docs/research/prereg/stage2_venue_v6_result/stage2_venue_v6.json'))['cells']
rng=np.random.default_rng(0)
def cnt(w,f): return np.array([c[f"{w}|{f}|{s}"]['per_1k']*40 for s in range(4501,4506)])
for w in('V0','V6','V6s'):
    R,X=cnt(w,'R'),cnt(w,'M-x')
    print(w,'R mean %.0f var/mean %.1f | M-x mean %.0f var/mean %.1f | true-ratio est %.2f'%(R.mean(),R.var(ddof=1)/R.mean(),X.mean(),X.var(ddof=1)/X.mean(),X.sum()/R.sum()))
def nb(m,phi,size): 
    return rng.poisson(m,size) if phi<=1 else rng.negative_binomial(m/(phi-1),1/phi,size)
for phi in(1,2,4):
  for mean in(56,76):
    print('phi',phi,'R meals',mean,{r: round(float(((nb(mean*r,phi,(40000,5))<1.2*nb(mean,phi,(40000,5))).sum(1)>=4).mean()),2) for r in(0.9,1.0,1.1,1.2)})
