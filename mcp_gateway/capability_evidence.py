"""Read-only lookup of historical capability evidence in the existing ecology."""
import hashlib
import json
import re

ECOLOGY = "organism/JANUS_REPOSITORY_ECOLOGY_v1.3.json"
SHA = re.compile(r"[0-9a-f]{40}")
KEY = re.compile(r"[a-z][a-z0-9_]{0,63}")
WORKFLOW = re.compile(r"\.github/workflows/[A-Za-z0-9_.-]+\.ya?ml")


def _blob(text):
    raw = text.encode("utf-8")
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def _sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def lookup(api, root_repo, public_organs, capability):
    """No dispatch, writes, secret binding, or claim of current readiness."""
    result = {"capability": capability, "execution_authorized": False,
              "current_runtime_verified": False, "new_implementation_justified": False}
    if not isinstance(capability, str) or not KEY.fullmatch(capability):
        raise ValueError("INVALID_CAPABILITY_KEY")
    try:
        root_head = api.get_main_head(root_repo)
        if not _sha(root_head):
            raise ValueError("ROOT_HEAD_INVALID")
        item = api.get_file(root_repo, ECOLOGY, root_head)
        if _blob(item["content"]) != item["sha"]:
            raise ValueError("ECOLOGY_BLOB_MISMATCH")
        ecology = json.loads(item["content"])
        if ecology.get("schema") != "janus.organism.repository_ecology.v1":
            raise ValueError("ECOLOGY_SCHEMA")
        entries = ecology["capability_evidence"]["entries"]
        if not isinstance(entries, dict) or len(entries) > 128:
            raise ValueError("EVIDENCE_CATALOG_BOUND")
        if capability not in entries:
            return {**result, "status": "UNKNOWN_SEARCH_EXISTING_CODE", "catalog_commit": root_head}
        row = entries[capability]
        organ = row["organ"]
        repo = public_organs.get(organ)
        if not repo or row["repository"] != repo:
            raise ValueError("OWNER_NOT_PUBLIC_ALLOWLIST")
        if not _sha(row["commit"]) or not _sha(row["blob"]) or not WORKFLOW.fullmatch(row["path"]):
            raise ValueError("SOURCE_PIN_INVALID")
        if row["observed_status"] not in {"PASS", "HOLD", "FAIL"}:
            raise ValueError("EVIDENCE_STATUS_INVALID")
        if any(type(row[k]) is not int or row[k] <= 0 for k in ("run_id", "job_id")):
            raise ValueError("RUN_PIN_INVALID")
        if not isinstance(row["limitation"], str) or len(row["limitation"]) > 400:
            raise ValueError("LIMITATION_INVALID")
        source = api.get_file(repo, row["path"], row["commit"])
        if source["sha"] != row["blob"] or _blob(source["content"]) != row["blob"]:
            raise ValueError("PINNED_SOURCE_MISMATCH")
        head = api.get_main_head(repo)
        if not _sha(head):
            raise ValueError("OWNER_HEAD_INVALID")
        return {**result, "status": "HISTORICAL_MATCHING_HEAD" if head == row["commit"] else "HISTORICAL_HEAD_DRIFT",
                "catalog_commit": root_head, "catalog_blob": item["sha"],
                "organ": organ, "repository": repo, "observed_commit": row["commit"],
                "current_head": head, "source_path": row["path"], "source_blob": row["blob"],
                "historical_status": row["observed_status"], "limitation": row["limitation"],
                "run_url": f"https://github.com/{repo}/actions/runs/{row['run_id']}/job/{row['job_id']}",
                "next_action": "REUSE_OR_RECHECK_EXISTING_IMPLEMENTATION"}
    except (ValueError, KeyError, TypeError, AttributeError, RuntimeError, OSError):
        return {**result, "status": "HOLD_EVIDENCE_UNAVAILABLE_OR_INVALID"}
