"""Fit neutral-throttle speed decay to matched HUD samples, with whole-round holdout."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

def samples(root):
    rounds=[]
    for f in sorted(root.glob('run_*/completed.json')):
        path=f.with_name('trajectory.jsonl')
        if not path.exists():continue
        rows=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
        pairs=[]
        for a,b in zip(rows,rows[1:]):
            if not all(r.get('speed_source')=='hud_ocr' and r.get('throttle')==0
                       and r.get('rudder')==0 and r.get('bow_near_shore') is False
                       and isinstance(r.get('speed_knots'),(int,float)) and 1<=r['speed_knots']<=40 for r in (a,b)):continue
            dt=b['time']-a['time']
            if .5<=dt<=6 and b['tick']==a['tick']+1:
                pairs.append((a['speed_knots'],b['speed_knots'],dt))
        if len(pairs)>=3:rounds.append(pairs)
    return rounds

def loss(rounds,factor):
    return mean(mean(abs(v*math.exp(-math.log(10)*factor*t/65)-end) for v,end,t in pairs) for pairs in rounds)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('logs',type=Path);args=ap.parse_args()
    data=samples(args.logs)
    if len(data)<8:raise SystemExit('Insufficient independent rounds')
    split=int(len(data)*.7);train,test=data[:split],data[split:]
    factor=min([.4,.6,.8,1,1.2,1.5,2],key=lambda x:loss(train,x))
    print(json.dumps(dict(training=len(train),validation=len(test),pairs=sum(map(len,data)),factor=factor,
                          baseline=loss(test,1),candidate=loss(test,factor))))
