import json
import unittest
from mcp_gateway.capability_evidence import ECOLOGY, _blob, lookup

ROOT = "Hawkar-usls/Janus"
OWNER = "Hawkar-usls/Janus-Demiurge"
HEAD = "a" * 40
PATH = ".github/workflows/example.yml"
BODY = "name: example\n"

class API:
    def __init__(self):
        self.head = HEAD
        self.row = {"organ": "orchestrator", "repository": OWNER, "commit": HEAD,
                    "path": PATH, "blob": _blob(BODY), "observed_status": "PASS",
                    "run_id": 12, "job_id": 34, "limitation": "FTS only"}
        self.calls = []
        self.bad_source = False
    def get_main_head(self, repo):
        self.calls.append(("head", repo))
        return HEAD if repo == ROOT else self.head
    def get_file(self, repo, path, ref):
        self.calls.append(("file", repo, path, ref))
        if path == ECOLOGY:
            content = json.dumps({"schema": "janus.organism.repository_ecology.v1",
                                  "capability_evidence": {"entries": {"cortex": self.row}}})
        else:
            content = "tampered" if self.bad_source else BODY
        return {"content": content, "sha": _blob(content)}

class CapabilityTests(unittest.TestCase):
    def setUp(self):
        self.api = API()
    def call(self, key="cortex"):
        return lookup(self.api, ROOT, {"orchestrator": OWNER}, key)
    def test_matching_head(self):
        r = self.call()
        self.assertEqual(r["status"], "HISTORICAL_MATCHING_HEAD")
        self.assertEqual(r["historical_status"], "PASS")
        self.assertFalse(r["current_runtime_verified"])
        self.assertFalse(r["execution_authorized"])
        self.assertEqual(len(self.api.calls), 4)
    def test_drift(self):
        self.api.head = "b" * 40
        self.assertEqual(self.call()["status"], "HISTORICAL_HEAD_DRIFT")
    def test_hold_not_green(self):
        self.api.row["observed_status"] = "HOLD"
        self.assertEqual(self.call()["historical_status"], "HOLD")
    def test_failure_not_green(self):
        self.api.row["observed_status"] = "FAIL"
        self.assertEqual(self.call()["historical_status"], "FAIL")
    def test_unknown_no_build(self):
        r = self.call("unknown")
        self.assertEqual(r["status"], "UNKNOWN_SEARCH_EXISTING_CODE")
        self.assertFalse(r["new_implementation_justified"])
        self.assertEqual(len(self.api.calls), 2)
    def test_wrong_owner(self):
        self.api.row["repository"] = "owner/private"
        self.assertEqual(self.call()["status"], "HOLD_EVIDENCE_UNAVAILABLE_OR_INVALID")
        self.assertEqual(len(self.api.calls), 2)
    def test_private_slot(self):
        self.api.row["organ"] = "private_slot"
        self.assertEqual(self.call()["status"], "HOLD_EVIDENCE_UNAVAILABLE_OR_INVALID")
    def test_bad_path(self):
        self.api.row["path"] = "../../secret"
        self.assertEqual(self.call()["status"], "HOLD_EVIDENCE_UNAVAILABLE_OR_INVALID")
    def test_tampered_source(self):
        self.api.bad_source = True
        self.assertEqual(self.call()["status"], "HOLD_EVIDENCE_UNAVAILABLE_OR_INVALID")
    def test_bad_run(self):
        self.api.row["job_id"] = True
        self.assertEqual(self.call()["status"], "HOLD_EVIDENCE_UNAVAILABLE_OR_INVALID")
    def test_invalid_key(self):
        with self.assertRaises(ValueError): self.call("../secret")
        self.assertEqual(self.api.calls, [])
    def test_unavailable(self):
        def fail(repo): raise RuntimeError("private detail")
        self.api.get_main_head = fail
        r = self.call()
        self.assertEqual(r["status"], "HOLD_EVIDENCE_UNAVAILABLE_OR_INVALID")
        self.assertNotIn("private detail", json.dumps(r))

if __name__ == "__main__": unittest.main()
