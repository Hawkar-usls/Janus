"""Read-only, source-bound inquiry adapter. No agent impersonation or authority expansion."""
from __future__ import annotations
import hashlib, json, time
from .organism_tools import ORGAN_REPOS

PATH=".janus/JANUS_ORGANISM_LINK.json"
QUESTIONS=("has_role","has_consumes","has_emits","has_routes","write_denied","evidence_authority")
def hash_doc(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def read_link(api, organ):
    if organ not in ORGAN_REPOS: raise ValueError("public allowlist only")
    repo=ORGAN_REPOS[organ]
    t=time.perf_counter_ns(); c=time.process_time_ns()
    try:
        ref=api.get_main_head(repo)
        r=api.get_file(repo,PATH,ref)
        raw=r["content"].encode()
        blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        d=json.loads(raw)
        if r["sha"]!=blob or d.get("member_repository")!=repo or d.get("organ_key")!=organ:
            raise ValueError("source mismatch")
        result={"status":"SOURCE_READ","organ":organ,"repo":repo,"ref":ref,"blob":blob,
                "values":{"has_role":bool(d.get("role")),"has_consumes":bool(d.get("consumes")),
                          "has_emits":bool(d.get("emits")),"has_routes":bool(d.get("routes_to")),
                          "write_denied":d.get("cross_repo_write_default")=="DENY" if "cross_repo_write_default" in d else None,
                          "evidence_authority":d.get("evidence_authority") if type(d.get("evidence_authority")) is bool else None},
                "bytes":len(raw)}
    except Exception:
        result={"status":"UNKNOWN","organ":organ,"repo":repo,"values":{},"bytes":0}
    result.update(wall_ns=time.perf_counter_ns()-t,cpu_ns=time.process_time_ns()-c)
    return result

def ask(api, requester, target, question):
    if requester not in ORGAN_REPOS or target not in ORGAN_REPOS or question not in QUESTIONS:
        raise ValueError("unknown public organ or question")
    # requester is a label, not authenticated actor identity.
    r=read_link(api,target)
    a=r["values"].get(question)
    return {"schema":"janus.akinator.source_inquiry.v1","requester_label":requester,
            "target":target,"question":question,"answer":a,
            "status":"OBSERVED_DECLARATION" if type(a) is bool else "UNKNOWN",
            "source":{k:v for k,v in r.items() if k!="values"},
            "authority_delta":0,"agent_response":False,"world_truth":False}

def install_inquiry(mcp,api):
    @mcp.tool(name="janus.akinator_source_inquiry")
    def inquiry(requester: str,target: str,question: str)->dict:
        """Read an allowlisted public organ's declared metadata. No actual agent dialogue."""
        return ask(api,requester,target,question)
