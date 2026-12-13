"""Actual MCP HTTP lifecycle, with a local GitHub API fixture (no credentials/network provider)."""
import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

from mcp_gateway.capability_evidence import ECOLOGY
from mcp_gateway.organism_tools import ORGAN_REPOS

ROOT = "Hawkar-usls/Janus"
OWNER = "Hawkar-usls/Janus-Demiurge"
ROOT_HEAD = "a" * 40
OWNER_HEAD = "b" * 40
OLD_HEAD = "c" * 40
SOURCE = ".github/workflows/fixture.yml"
BODY = "name: isolated transport fixture\n"

def blob(s):
    b = s.encode("utf-8")
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()

def row(commit, status):
    return {"organ":"orchestrator", "repository":OWNER, "commit":commit,
            "path":SOURCE, "blob":blob(BODY), "run_id":1, "job_id":2,
            "observed_status":status, "limitation":"Synthetic transport fixture only"}

def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

class CapabilityTransport(unittest.TestCase):
    def test_current_catalog(self):
        data = json.loads(Path(ECOLOGY).read_text(encoding="utf-8"))
        self.assertEqual(data["version"], "1.4.0")
        e = data["capability_evidence"]["entries"]
        self.assertEqual(len(e), 5)
        self.assertEqual(e["scheduled_reliability"]["observed_status"], "FAIL")
        self.assertEqual(e["beetle_discovery"]["observed_status"], "HOLD")
        for value in e.values():
            self.assertEqual(ORGAN_REPOS[value["organ"]], value["repository"])

    def test_real_mcp_http_with_fixture_upstream(self):
        actual_catalog = json.loads(Path(ECOLOGY).read_text(encoding="utf-8"))
        actual_catalog["capability_evidence"]["entries"] = {
            "matching":row(OWNER_HEAD,"PASS"),
            "drift":row(OLD_HEAD,"FAIL"),
            "held":row(OWNER_HEAD,"HOLD"),
        }
        actual_catalog = json.dumps(actual_catalog)
        calls = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_GET(self):
                u = urlsplit(self.path)
                calls.append((u.path, parse_qs(u.query), bool(self.headers.get("Authorization"))))
                def file_response(body):
                    return {"type":"file", "content":base64.b64encode(body.encode()).decode(),
                            "sha":blob(body), "size":len(body.encode())}
                result = None
                if u.path == f"/repos/{ROOT}/git/ref/heads/main":
                    result = {"object":{"type":"commit","sha":ROOT_HEAD}}
                elif u.path == f"/repos/{OWNER}/git/ref/heads/main":
                    result = {"object":{"type":"commit","sha":OWNER_HEAD}}
                elif u.path == f"/repos/{ROOT}/contents/{ECOLOGY}" and parse_qs(u.query)=={"ref":[ROOT_HEAD]}:
                    result = file_response(actual_catalog)
                elif u.path == f"/repos/{OWNER}/contents/{SOURCE}" and parse_qs(u.query) in ({"ref":[OWNER_HEAD]},{"ref":[OLD_HEAD]}):
                    result = file_response(BODY)
                if result is None:
                    self.send_error(404)
                    return
                raw = json.dumps(result).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        upstream = ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread = threading.Thread(target=upstream.serve_forever,daemon=True)
        thread.start()
        gateway_port=port()
        child = (
            "from mcp_gateway import server\n"
            "from mcp_gateway.github_api import GitHubConfig\n"
            f"server.api.config=GitHubConfig(token=None,api_base='http://127.0.0.1:{upstream.server_port}',timeout_seconds=5)\n"
            f"server.mcp.run(transport='streamable-http',host='127.0.0.1',port={gateway_port},streamable_http_path='/mcp')\n"
        )
        env = {k:os.environ[k] for k in ("PATH","SYSTEMROOT","WINDIR","LANG","LC_ALL") if k in os.environ}
        env.update(JANUS_ALLOW_WRITES="0", PYTHONUNBUFFERED="1")
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen([sys.executable,"-c",child],env=env,stdout=log,stderr=log)
            session = None
            version = None
            seq = 0
            def rpc(method, params=None, notification=False):
                nonlocal seq,session,version
                seq += 1
                msg={"jsonrpc":"2.0","method":method}
                if params is not None: msg["params"]=params
                if not notification: msg["id"]=seq
                headers={"Accept":"application/json, text/event-stream","Content-Type":"application/json"}
                if session: headers["Mcp-Session-Id"]=session
                if version: headers["MCP-Protocol-Version"]=version
                conn=http.client.HTTPConnection("127.0.0.1",gateway_port,timeout=15)
                try:
                    conn.request("POST","/mcp",json.dumps(msg),headers)
                    r=conn.getresponse()
                    session=r.getheader("Mcp-Session-Id") or session
                    if notification:
                        self.assertIn(r.status,(200,202,204))
                        return
                    self.assertEqual(r.status,200)
                    if "text/event-stream" in (r.getheader("Content-Type") or ""):
                        data=None
                        for _ in range(128):
                            line=r.readline(1024*1024)
                            if not line: break
                            if line.startswith(b"data:"):
                                candidate=json.loads(line[5:])
                                if candidate.get("id")==seq:
                                    data=candidate
                                    break
                        self.assertIsNotNone(data)
                    else:
                        data=json.loads(r.read(1024*1024))
                    self.assertEqual(data.get("id"),seq)
                    self.assertNotIn("error",data)
                    return data["result"]
                finally:
                    conn.close()
            def tool(name,args):
                result=rpc("tools/call",{"name":name,"arguments":args})
                self.assertFalse(result.get("isError",False),result)
                if isinstance(result.get("structuredContent"),dict):
                    return result["structuredContent"]
                return json.loads(next(x["text"] for x in result["content"] if x.get("type")=="text"))
            try:
                for _ in range(100):
                    if proc.poll() is not None:
                        self.fail("MCP server exited before startup")
                    try:
                        with socket.create_connection(("127.0.0.1",gateway_port),timeout=0.2): pass
                        break
                    except OSError: time.sleep(0.1)
                else: self.fail("MCP startup timeout")
                result=rpc("initialize",{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"omni-r51-exam","version":"1"}})
                version=result["protocolVersion"]
                rpc("notifications/initialized",notification=True)
                registered_tools = {entry["name"] for entry in rpc("tools/list")["tools"]}
                self.assertIn("janus.capability_evidence", registered_tools)
                self.assertIn("janus.eye_scene", registered_tools)
                self.assertEqual(tool("janus.health",{})["repository_ecology"],"1.4.0")
                for key,expected,historical in [
                    ("matching","HISTORICAL_MATCHING_HEAD","PASS"),
                    ("drift","HISTORICAL_HEAD_DRIFT","FAIL"),
                    ("held","HISTORICAL_MATCHING_HEAD","HOLD"),
                    ("unknown","UNKNOWN_SEARCH_EXISTING_CODE",None),
                ]:
                    v=tool("janus.capability_evidence",{"capability":key})
                    self.assertEqual(v["status"],expected)
                    self.assertEqual(v.get("historical_status"),historical)
                    for flag in ("execution_authorized","current_runtime_verified","new_implementation_justified"):
                        self.assertIs(v[flag],False)
                self.assertEqual(len(calls),14)
                self.assertFalse(any(c[2] for c in calls))
                print("OMNI_R51_MCP_HTTP_4_CASES_PASS__LOCAL_UPSTREAM_FIXTURE__14_READS__NO_AUTH")
            finally:
                proc.terminate()
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                upstream.shutdown()
                upstream.server_close()
                thread.join(timeout=3)
