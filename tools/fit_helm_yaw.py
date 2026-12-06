"""Fit the neutral-helm yaw decay time on earlier rounds; report errors on later rounds."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

def samples(root):
    rounds=[]
    for marker in sorted(root.glob('run_*/completed.json')):
        rows=[json.loads(line) for line in marker.with_name('trajectory.jsonl').open(encoding='utf8')]
        examples=[]
        for a,b,c in zip(rows,rows[1:],rows[2:]):
            if not all(r.get('rudder')==0 and r.get('pose_source')=='fresh' and r.get('heading_source')=='bow'
                       and r.get('bow_near_shore') is not True and isinstance(r.get('heading_deg'),(int,float))
                       for r in (a,b,c)):continue
            first,second=b['time']-a['time'],c['time']-b['time']
            if not (.5<first<8 and .5<second<8 and a['epoch']==b['epoch']==c['epoch']):continue
            rate=((b['heading_deg']-a['heading_deg']+180)%360-180)/first
            delta=(c['heading_deg']-b['heading_deg']+180)%360-180
            if .1<abs(rate)<10 and abs(delta)<10*second:examples.append((rate,second,delta))
        if len(examples)>=3:rounds.append(examples)
    return rounds

def error(rounds,tau):
    return mean(mean(abs(rate*tau*(-math.expm1(-seconds/tau))-delta)
                     for rate,seconds,delta in examples) for examples in rounds)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('logs',type=Path);args=parser.parse_args()
    rounds=samples(args.logs)
    if len(rounds)<6:raise SystemExit('Insufficient independent rounds')
    cut=int(len(rounds)*.7);train,test=rounds[:cut],rounds[cut:]
    tau=min((1,2,3,4,6,8),key=lambda candidate:error(train,candidate))
    print(dict(train=len(train),test=len(test),examples=sum(map(len,rounds)),tau=tau,
               baseline_mae=error(test,4),candidate_mae=error(test,tau)))
