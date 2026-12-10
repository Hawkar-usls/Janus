"""Train a JANUS-owned small neural predictor on source declarations, not external LLMs."""
import json, math, random, time, os, sys, hashlib
from pathlib import Path
from mcp_gateway.akinator_inquiry import read_link, QUESTIONS, hash_doc
from mcp_gateway.organism_tools import ORGAN_REPOS
from mcp_gateway.github_api import GitHubAPI

def sigmoid(x): return 1/(1+math.exp(-max(-40,min(40,x))))
class Net:
    def __init__(self):
        r=random.Random(19)
        self.w=[[r.uniform(-.1,.1) for _ in range(len(QUESTIONS)+1)] for _ in range(8)]
        self.v=[r.uniform(-.1,.1) for _ in range(9)]
    def forward(self,i):
        x=[float(i==j) for j in range(len(QUESTIONS))]+[1.]
        h=[math.tanh(sum(a*b for a,b in zip(w,x))) for w in self.w]+[1.]
        return x,h,sigmoid(sum(a*b for a,b in zip(self.v,h)))
    def learn(self,i,y):
        x,h,p=self.forward(i); e=p-int(y); old=self.v[:]
        for j in range(9): self.v[j]-=.05*e*h[j]
        for j in range(8):
            for k in range(len(x)): self.w[j][k]-=.05*e*old[j]*(1-h[j]**2)*x[k]
    def state(self): return {"w":self.w,"v":self.v}

def main():
    # Historical executable predictor, verified against Git blob identity.
    p=Path(os.environ["TACHYON_SOURCE"])
    raw=p.read_bytes()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()=="07d70520718044199694670605484ca417d93649"
    import importlib.util
    spec=importlib.util.spec_from_file_location("historical_tachyon",p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert mod.prefix_contract()==24
    api=GitHubAPI(); net=Net(); initial=hash_doc(net.state())
    keys=sorted(ORGAN_REPOS); train=[k for i,k in enumerate(keys) if i%3!=0]; exam=[k for i,k in enumerate(keys) if i%3==0]
    events=[]; start=time.perf_counter_ns(); cpu=time.process_time_ns()
    def record(e):
        e["seq"]=len(events);e["prev"]=events[-1]["sha256"] if events else None
        e["sha256"]=hash_doc(e);events.append(e)
    samples=[]; observations=[]
    for k in train:
        r=read_link(api,k);observations.append(r)
        for i,q in enumerate(QUESTIONS):
            a=r["values"].get(q)
            if type(a) is bool:samples.append((i,a))
    rng=random.Random(23)
    t=time.perf_counter_ns()
    for _ in range(35):
        rng.shuffle(samples)
        for i,a in samples:net.learn(i,a)
    training_ns=time.perf_counter_ns()-t
    weights=net.state(); learned=hash_doc(weights)
    pred=mod.Predictor("symbiosis"); next_pred=None
    counts=[ [sum(i==j and y is False for i,y in samples),sum(i==j and y is True for i,y in samples)] for j in range(len(QUESTIONS))]
    scores=[]
    for k in exam:
        forecasts=[]
        # All question forecasts committed before any source request for this member.
        for i,q in enumerate(QUESTIONS):
            a,b=counts[i];base=(b+1)/(a+b+2)
            forecasts.append({"question":q,"neural":net.forward(i)[2],"frequency":base,"uniform":.5})
        record({"kind":"PRECOMMIT","target":k,"forecasts":forecasts,"weights":learned,"historical_tachyon_next":next_pred})
        r=read_link(api,k); observations.append(r)
        record({"kind":"OBSERVATION","source":r})
        # Historical sequence predictor runs on observed booleans, not hidden truth.
        for f in forecasts:
            y=r["values"].get(f["question"])
            if type(y) is not bool: continue
            row={**f,"target":k,"answer":y,"tachyon_prediction":next_pred if f["question"]=="evidence_authority" and next_pred in (0,1) else None}
            scores.append(row)
            if f["question"]=="evidence_authority": next_pred=pred.observe(int(y))
    metrics={m:sum((r[m]-int(r["answer"]))**2 for r in scores)/len(scores) if scores else None for m in ("neural","frequency","uniform")}
    result={"status":"SOURCE_DECLARATION_PILOT","train_members":train,"heldout_members":exam,"training_examples":len(samples),"weight_before":initial,"weight_after":learned,
            "weights_changed":initial!=learned,"brier":metrics,"verified_labels":len(scores),"source_reads":sum(r["status"]=="SOURCE_READ" for r in observations),
            "tachyon_forecasts":sum(r["tachyon_prediction"] is not None for r in scores),
            "tachyon_correct":sum(r["tachyon_prediction"]==int(r["answer"]) for r in scores if r["tachyon_prediction"] is not None),
            "training_ns":training_ns,"wall_ns":time.perf_counter_ns()-start,"cpu_ns":time.process_time_ns()-cpu,
            "source_bytes":sum(r["bytes"] for r in observations),"remote_compute":"UNMEASURED","scores":scores,"events":events,
            "independent_exam":False,"agent_dialogue":False,"native_demiurge_update":False,"promotion":False}
    Path("akinator-r11-result.json").write_text(json.dumps(result,indent=2))
    Path("akinator-r11-weights.json").write_text(json.dumps(weights))
    print("AKINATOR_R11",json.dumps({k:v for k,v in result.items() if k not in ("scores","events")}))
if __name__=="__main__": main()
