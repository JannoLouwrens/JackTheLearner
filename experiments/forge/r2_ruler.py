"""J43 / forge r2 ruler (OPEN line 1): J32 B20-bins16 truncated at 300k by the frozen metric.
Re-runnable: PYTHONPATH=. python experiments/forge/r2_ruler.py — prints per-run late sustained rate,
late meals a life (lives starting >= 150k and ending <= 300k), the sighted mean, and unit hours."""
import json,glob,statistics as st
from experiments.forge.metric import sustained_rate, metric_hash
from experiments import pilot_b_report as R
T=300_000
rows=[];durs=[]
for f in sorted(glob.glob('/data/jack-logs/pilot_b20/chains/b20_s*.json')):
    d=json.load(open(f)); durs.append((f.split('/')[-1], len(d['cells']), round(d['kernel']['duration_s']/3600,2)))
    for name,r in d['cells'].items():
        lv=[(l['decisions'], l['cause']=='capped', l['intake'], l['basal_drain']) for l in r['lives'] if l['cause']!='unfinished']
        sr=sustained_rate(lv,T,0.5)
        t,ms=0,[]
        for l in r['lives']:
            if l['cause']!='unfinished' and t>=T//2 and t+l['decisions']<=T: ms.append(R._meals(l))
            t+=l['decisions']
        rows.append((name,round(sr,3),round(sum(ms)/len(ms),2) if ms else None,len(ms)))
for r in rows: print(r)
s=[r for r in rows if 'blind' not in r[0]]
print('sighted n',len(s),'sustained mean',round(st.mean(r[1] for r in s),3),'min',min(r[1] for r in s),'max',max(r[1] for r in s))
print('late meals mean',round(st.mean(r[2] for r in s),2),'min',min(r[2] for r in s))
print(durs)
print('metric', metric_hash()[:12])
