"""Research fixture only: immutable Git commits, non-force CAS, no provider calls."""
import json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REF = 'refs/heads/synthetic-ledger'
FILE = 'ledger.json'

def git(repo, *args, input=None, check=True):
    return subprocess.run(['git', '-C', str(repo), *args], input=input, text=True,
                          capture_output=True, check=check)

def state(repo, sha):
    return json.loads(git(repo, 'show', f'{sha}:{FILE}').stdout)

def head(repo):
    return git(repo, 'rev-parse', REF).stdout.strip()

def candidate(repo, old, ledger):
    blob = git(repo, 'hash-object', '-w', '--stdin', input=json.dumps(ledger, sort_keys=True)+'\n').stdout.strip()
    tree = git(repo, 'mktree', input=f'100644 blob {blob}\t{FILE}\n').stdout.strip()
    args = ['commit-tree', tree] + (['-p', old] if old else [])
    return git(repo, *args, input='Synthetic research ledger\n').stdout.strip()

def apply(s, identity, amount):
    valid = lambda x: type(x) is int and 0 <= x <= 10**9
    if (s.get('fixture') is not True or s.get('live_submission_authority') is not False
        or s.get('production') is not False or s.get('epoch') != 'SYNTHETIC-W1'
        or type(s.get('frozen')) is not bool or not valid(s.get('version'))
        or not valid(s.get('weekly_units')) or not valid(s.get('floor_units'))
        or type(s.get('reservations')) is not dict):
        return 'HOLD_STATE', None
    entries = s['reservations']
    if any(not re.fullmatch(r'[A-Z0-9_-]{1,64}', k) or not valid(v) or v == 0 for k,v in entries.items()):
        return 'HOLD_STATE', None
    if not isinstance(identity,str) or not re.fullmatch(r'[A-Z0-9_-]{1,64}',identity) or not valid(amount) or amount == 0:
        return 'HOLD_INPUT', None
    if s['frozen']: return 'HOLD_UNCERTAIN', None
    if identity in entries: return 'HOLD_DUPLICATE', None
    if s['weekly_units'] - sum(entries.values()) - amount < s['floor_units']:
        return 'HOLD_BUDGET', None
    return 'SIMULATED_RESERVE', dict(s, version=s['version']+1, reservations={**entries,identity:amount})

def publish(repo, old, new):
    return git(repo, 'update-ref', REF, new, old, check=False).returncode == 0

def exam():
    checks = []
    def verify(name, condition):
        checks.append({'name':name,'pass':bool(condition)})
    with tempfile.TemporaryDirectory() as d:
        r=Path(d); git(r,'init','--bare','-q'); git(r,'config','user.name','Research fixture'); git(r,'config','user.email','fixture@example.invalid')
        s={'fixture':True,'epoch':'SYNTHETIC-W1','version':0,'weekly_units':5000,'floor_units':3000,'reservations':{},'frozen':False,'production':False,'live_submission_authority':False}
        initial=candidate(r,None,s); git(r,'update-ref',REF,initial)
        verify('initial round trip',state(r,initial)==s)
        da,a=apply(s,'AURA',1100); db,b=apply(s,'ROWAN',1100)
        verify('both individually admissible',da==db=='SIMULATED_RESERVE')
        ca,cb=candidate(r,initial,a),candidate(r,initial,b)
        verify('distinct sibling commits',ca!=cb)
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes=list(pool.map(lambda c:publish(r,initial,c),[ca,cb]))
        verify('exactly one CAS winner',sum(outcomes)==1)
        winner=head(r); persisted=state(r,winner)
        verify('no double reservation',len(persisted['reservations'])==1 and sum(persisted['reservations'].values())==1100)
        verify('stale retry rejected',not publish(r,initial,cb if winner==ca else ca))
        verify('stale retry unchanged',head(r)==winner)
        verify('fresh losing request denied',apply(persisted,'OTHER',1100)[0]=='HOLD_BUDGET')
        verify('duplicate request denied',apply(persisted,next(iter(persisted['reservations'])),1)[0]=='HOLD_DUPLICATE')
        _,pending=apply(persisted,'UNPUBLISHED',500)
        # Child writes a candidate object and exits before publishing the ref.
        child=subprocess.run([sys.executable,'-c','import os,sys,json; from financial_immunity import candidate; print(candidate(sys.argv[1],sys.argv[2],json.loads(sys.argv[3])),flush=True); os._exit(37)',str(r),winner,json.dumps(pending)],cwd=Path(__file__).parent,capture_output=True,text=True)
        orphan=child.stdout.strip()
        verify('abrupt process exit before publish',child.returncode==37 and state(r,orphan)==pending)
        verify('unpublished object not visible',head(r)==winner and 'UNPUBLISHED' not in state(r,head(r))['reservations'])
        # Separate process commits via Git update-ref then exits without caller acknowledgement.
        child=subprocess.run([sys.executable,'-c','import os,subprocess,sys; subprocess.run(["git","-C",sys.argv[1],"update-ref",sys.argv[2],sys.argv[3],sys.argv[4]],check=True); os._exit(38)',str(r),REF,orphan,winner])
        verify('post-publish process exit',child.returncode==38)
        restored=state(r,head(r)); verify('durable result recovered',head(r)==orphan and restored['reservations'].get('UNPUBLISHED')==500)
        verify('retry after lost acknowledgement denied',apply(restored,'UNPUBLISHED',500)[0]=='HOLD_DUPLICATE')
        verify('uncertain frozen state denied',apply(dict(restored,frozen=True),'NEW',1)[0]=='HOLD_UNCERTAIN')
        verify('invalid balance denied',apply(dict(restored,weekly_units=None),'NEW',1)[0]=='HOLD_STATE')
        verify('negative reserve denied',apply(dict(restored,reservations={'BAD':-1}),'NEW',1)[0]=='HOLD_STATE')
        verify('live authority denied',apply(dict(restored,live_submission_authority=True),'NEW',1)[0]=='HOLD_STATE')
        verify('invalid amount denied',apply(restored,'NEW',True)[0]=='HOLD_INPUT')
        verify('floor preserved',restored['weekly_units']-sum(restored['reservations'].values())>=restored['floor_units'])
    return {'schema':'janus.rowan.r1.1.local_git_exam.v1','passed':sum(c['pass'] for c in checks),'total':len(checks),'checks':checks,'provider_calls':0,'production':False,'live_submission_authority':False,'limitations':['local Git processes, not separate Actions runners','no power-loss or fsync test','no release or reset semantics, provider guarantees unverified']}

if __name__=='__main__':
    result=exam(); print(json.dumps(result,indent=2)); sys.exit(result['passed']!=result['total'])
