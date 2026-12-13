from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable

# Public/default MCP-visible organs. Repository names here are an explicit allowlist.
ORGAN_REPOS: dict[str, str] = {
    "gateway": "Hawkar-usls/Janus",
    "memory": "Hawkar-usls/janus-meta-registry",
    "proof_spine": "Hawkar-usls/Janus-Fundamentum",
    "causal_witness": "Hawkar-usls/AIFC",
    "guardian_cortex": "Hawkar-usls/Demi_Head",
    "orchestrator": "Hawkar-usls/Janus-Demiurge",
    "operator_hands": "Hawkar-usls/-Terminal-for-Janus",
    "left_context": "Hawkar-usls/Hrain",
    "right_association": "Hawkar-usls/iNaiHR",
    "measurement_bench": "Hawkar-usls/janus-io-public",
    "sensorimotor_mesh": "Hawkar-usls/janus-distributed-ai-swarm",
    "hypothesis_metabolism": "Hawkar-usls/janus-lapis",
    "symbolic_imagination": "Hawkar-usls/aura-oracle-tg",
    "anomaly_lab": "Hawkar-usls/TOPA",
    "observatory": "Hawkar-usls/Janus-Cosmos",
    "simulation_habitat": "Hawkar-usls/Janus_Genesis",
    "voice": "Hawkar-usls/The-Voice-of-Janus",
    "physical_voice": "Hawkar-usls/Echo-Pyramid",
    "materials_lab": "Hawkar-usls/SCOBY-D0",
    "feline_timing_lab": "Hawkar-usls/Fast-CAT-SHAiTan",
    "social_membrane": "Hawkar-usls/janus-first-followers-club-",
    "cinema": "Hawkar-usls/Janus_Cinema",
}

# Private node locators are never hard-coded into the public gateway source.
# A deployment must bind them explicitly and provide credentials that can read them.
PRIVATE_ORGAN_ENVS: dict[str, str] = {
    "somatosensory_skin": "JANUS_PRIVATE_SOMATOSENSORY_REPO",
    "private_measurement_substrate": "JANUS_PRIVATE_MEASUREMENT_REPO",
    "private_genesis_world": "JANUS_PRIVATE_GENESIS_WORLD_REPO",
}

ORGAN_BOUNDARIES: dict[str, str] = {
    "gateway": "ROUTING != TRUTH",
    "memory": "REGISTRY_PRESENCE != TRUTH",
    "proof_spine": "SCOPED_RESULT != UNIVERSAL_RESULT",
    "causal_witness": "CAUSAL_ORDER_PASS != PHYSICAL_MECHANISM",
    "guardian_cortex": "REVIEW != WORLD_TRUTH",
    "orchestrator": "DISPATCH != AUTHORITY",
    "operator_hands": "COMMAND != EVIDENCE",
    "left_context": "STRUCTURE != COMMAND",
    "right_association": "ASSOCIATION != EVIDENCE",
    "measurement_bench": "MEASUREMENT != MECHANISM",
    "sensorimotor_mesh": "TELEMETRY != PREDICTION",
    "hypothesis_metabolism": "RANKING != VALIDATION",
    "symbolic_imagination": "SYMBOLIC_OUTPUT != EMPIRICAL_EVIDENCE",
    "anomaly_lab": "UNRESOLVED != EXTRAORDINARY",
    "observatory": "SIGNAL_CANDIDATE != TECHNOSIGNATURE",
    "simulation_habitat": "SIMULATION != WORLD_EVIDENCE",
    "voice": "ACOUSTIC_MODEL != MEASURED_RESONANCE",
    "physical_voice": "DEVICE_OUTPUT != SCIENTIFIC_CLAIM",
    "somatosensory_skin": "SENSOR_OUTPUT != CALIBRATED_MEASUREMENT",
    "private_measurement_substrate": "RAW_PRIVATE_EVIDENCE != PUBLIC_REVIEWED_EVIDENCE",
    "private_genesis_world": "GAME_STATE != PHYSICAL_WORLD_STATE",
    "materials_lab": "MATERIAL_CANDIDATE != FIELD_VALIDATION",
    "feline_timing_lab": "CANDIDATE_GEOMETRY != BIOLOGICAL_EVENT_TRUTH",
    "social_membrane": "PUBLIC_HANDSHAKE != CONSENT_OR_AUTHORITY",
    "cinema": "CULTURAL_MECHANISM_CANDIDATE != ACQUIRED_ABILITY",
}

SPIRAL_STATE_CHANGE_REASONS = {
    "NEW_EVIDENCE",
    "RESOLVED_BLOCKER",
    "NEW_CONSTRAINT",
    "FALSIFIED_BRANCH",
    "NEW_DISCRIMINATING_TEST",
    "STRONGER_PROVENANCE_BOUNDARY",
    "SURVIVING_INVARIANT_AFTER_TRANCEPTION",
}

TRANCEPTION_KERNEL = {
    "FORWARD": "What follows if the current representation is correct?",
    "BACK": "What minimal prior state can independently generate the current observation?",
    "LEFT": "What is the strongest structurally analogous representation?",
    "RIGHT": "What is the strongest competing or mirror representation?",
    "FORWARD_AGAIN": "Does the invariant survive transformation without semantic retuning?",
    "BACK_AGAIN": "Can the result return to the earliest supported node without importing later knowledge?",
    "VETA_CHECK": "If many histories collapse into one state, mark provenance non-identifiable unless an independent identity anchor survives.",
}


def _resolve_organ(organ: str) -> tuple[str, str]:
    key = (organ or "").strip().lower()
    repo = ORGAN_REPOS.get(key)
    if repo is not None:
        return key, repo

    env_name = PRIVATE_ORGAN_ENVS.get(key)
    if env_name is not None:
        private_repo = (os.getenv(env_name) or "").strip()
        if not private_repo:
            raise ValueError(
                f"private JANUS node {key!r} is not bound; set {env_name} explicitly on the MCP deployment"
            )
        if "/" not in private_repo or private_repo.startswith("/") or private_repo.endswith("/"):
            raise ValueError(f"invalid private JANUS repository locator in {env_name}")
        return key, private_repo

    allowed = sorted(set(ORGAN_REPOS) | set(PRIVATE_ORGAN_ENVS))
    raise ValueError(f"unknown JANUS organ/subtissue: {organ!r}; allowed={allowed}")


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_spiral_pass_packet(
    question: str,
    turn: int = 0,
    parent_state_hash: str | None = None,
    active_constraints: list[str] | None = None,
    evidence_refs: list[str] | None = None,
) -> dict[str, Any]:
    """Build a deterministic 5D spiral packet for the host model; this does not execute the reasoning pass."""
    question = (question or "").strip()
    if not question:
        raise ValueError("question must be non-empty")
    if turn < 0:
        raise ValueError("turn must be >= 0")

    constraints = sorted({str(item).strip() for item in (active_constraints or []) if str(item).strip()})
    evidence = sorted({str(item).strip() for item in (evidence_refs or []) if str(item).strip()})
    seed = {
        "question": question,
        "turn": turn,
        "parent_state_hash": parent_state_hash,
        "active_constraints": constraints,
        "evidence_refs": evidence,
    }
    input_state_hash = _canonical_hash(seed)
    return {
        "schema": "janus.spiral.pass.packet.v1",
        "execution_model": "5D_EVENT_SOURCED_SPIRAL_WITH_TRANCEPTION",
        "spiral_law": "RETURN_TO_QUESTION_AT_HIGHER_STATE__NEVER_RETURN_TO_IDENTICAL_STATE",
        "question": question,
        "turn": turn,
        "parent_state_hash": parent_state_hash,
        "input_state_hash": input_state_hash,
        "active_constraints": constraints,
        "evidence_refs": evidence,
        "dimensions": [
            "D1_FORWARD_CAUSAL",
            "D2_REVERSE_CAUSAL",
            "D3_TRANCEPTION_LATERAL",
            "D4_ABSTRACTION_SCALE",
            "D5_TIME_IDENTITY_PROVENANCE",
        ],
        "tranception_kernel": TRANCEPTION_KERNEL,
        "organ_route": [
            "left_context",
            "right_association",
            "guardian_cortex",
            "hypothesis_metabolism",
            "measurement_bench_or_domain_lab_if_needed",
            "causal_witness_if_time_order_matters",
            "proof_spine_if_formalizable",
            "memory",
            "orchestrator",
        ],
        "checkpoint_anywhere": True,
        "required_output_fields": [
            "new_information",
            "surviving_invariants",
            "rejected_or_downgraded",
            "open_gates",
            "next_discriminating_test",
            "state_change_reasons",
            "next_state_hash",
        ],
        "allowed_state_change_reasons": sorted(SPIRAL_STATE_CHANGE_REASONS),
        "plateau_rule": "NO_JUSTIFIED_STATE_CHANGE => PLATEAU_OR_HOLD",
        "boundary": "TRANCEPTION_ROTATION != EVIDENCE; SPIRAL_ASCENT != CLAIM_PROMOTION",
    }


def validate_spiral_transition(
    previous_state_hash: str,
    next_state_hash: str,
    state_change_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Validate that a proposed next spiral turn is a real ascent rather than a repeated state."""
    previous = (previous_state_hash or "").strip().lower()
    nxt = (next_state_hash or "").strip().lower()
    if not previous or not nxt:
        raise ValueError("previous_state_hash and next_state_hash must be non-empty")

    reasons = sorted({str(item).strip().upper() for item in (state_change_reasons or []) if str(item).strip()})
    unknown = sorted(set(reasons) - SPIRAL_STATE_CHANGE_REASONS)
    accepted = sorted(set(reasons) & SPIRAL_STATE_CHANGE_REASONS)

    if previous == nxt:
        verdict = "PLATEAU_OR_HOLD"
        ascend_allowed = False
        reason = "REPEATED_STATE_HASH_IS_NOT_A_NEW_TURN"
    elif not accepted:
        verdict = "HOLD"
        ascend_allowed = False
        reason = "STATE_HASH_CHANGED_WITHOUT_JUSTIFIED_ASCENT_REASON"
    else:
        verdict = "ASCEND_ALLOWED"
        ascend_allowed = True
        reason = "STATE_CHANGED_WITH_DECLARED_TESTABLE_PAYOFF"

    return {
        "schema": "janus.spiral.transition.validation.v1",
        "previous_state_hash": previous,
        "next_state_hash": nxt,
        "accepted_state_change_reasons": accepted,
        "unknown_state_change_reasons": unknown,
        "ascend_allowed": ascend_allowed,
        "verdict": verdict,
        "reason": reason,
        "boundary": "ASCEND_ALLOWED != CLAIM_CONFIRMED",
    }


def _parse_clipped_json(item: dict[str, Any], clip: Callable[[str], tuple[str, bool]]) -> tuple[Any, bool]:
    text, truncated = clip(item["content"])
    try:
        content: Any = json.loads(text)
    except json.JSONDecodeError:
        content = text
    return content, truncated


# EYE spatial is a subtissue of the existing Genesis/EYE route, not a new
# repository member or an execution capability.
EYE_SPATIAL_REGISTRY = "Hawkar-usls/janus-meta-registry"
EYE_SPATIAL_CAPABILITY_PATH = "data/JANUS-EYE-OPEN-PERCEPTION-CAPABILITY-v1.0.json"
EYE_SPATIAL_CAPABILITY_REF = "716dd0fe2f53dcfc8423243e465d109a6fd6690c"
EYE_SPATIAL_BINDING_PATH = "EYE/integration/EYE-PLA-GENESIS-SPATIAL-BINDING-v1.0.json"
EYE_SPATIAL_BINDING_REF = "6b9825d6dcaddb066a463972e789d5d3aaae9ebe"
EYE_SPATIAL_SCENE_PATH = "experiments/janus-eye/r1/2026-11-26-run-45833030382.json"
EYE_SPATIAL_SCENE_REF = "777156992f0fd60da864c9c4a308291f548be262"

def read_eye_scene(api: Any, scene_id: str = "KUSTO_ZERO_NODE") -> dict[str, Any]:
    """Resolve a pinned, allowlisted scientific scene; no caller-controlled URLs or code."""
    if scene_id != "KUSTO_ZERO_NODE":
        raise ValueError("unknown EYE scene; only admitted public scene identifiers accepted")
    def read(path, ref):
        obj = api.get_file(EYE_SPATIAL_REGISTRY, path, ref)
        raw = obj["content"]
        if not isinstance(raw, str) or len(raw.encode("utf-8")) > 2_000_000:
            raise ValueError("invalid EYE record size")
        return json.loads(raw), {"repo":EYE_SPATIAL_REGISTRY,"path":path,"ref":ref,"sha":obj["sha"]}
    cap, cap_ref = read(EYE_SPATIAL_CAPABILITY_PATH, EYE_SPATIAL_CAPABILITY_REF)
    binding, bind_ref = read(EYE_SPATIAL_BINDING_PATH, EYE_SPATIAL_BINDING_REF)
    record, source = read(EYE_SPATIAL_SCENE_PATH, EYE_SPATIAL_SCENE_REF)
    if cap.get("schema") != "janus.eye.organ_capability.v1" or cap.get("organ_id") != "JANUS_EYE":
        raise ValueError("EYE capability contract mismatch")
    if cap.get("policy",{}).get("read_only_data") is not True or cap["policy"].get("production_promotion") is not False:
        raise ValueError("EYE capability authority mismatch")
    if binding.get("schema") != "janus.eye.spatial_binding.v1" or binding.get("authority_delta") != 0:
        raise ValueError("EYE binding mismatch")
    r = record["receipt"]
    if record.get("run_id") != 45833030382 or r.get("schema") != "janus.eye.scene_receipt.v1" or r.get("scene_id") != scene_id:
        raise ValueError("EYE receipt identity mismatch")
    if r.get("authority") != "MODELLED" or record.get("production_promotion") is not False:
        raise ValueError("EYE authority mismatch")
    return {"schema":"janus.eye.organism_read.v1","scene_id":scene_id,"authority":"MODELLED",
            "host_member":"simulation_habitat","capability":cap_ref,"binding":bind_ref,"source":source,
            "frame":r["frame"],"units":r["units"],"nodes":r["nodes"],"coverage_fraction":r["coverage_fraction"],
            "claim_ceiling":r["claim_ceiling"],"limitations":r["limitations"],
            "authority_delta":0,"write_back":False,"production_promotion":False,
            "boundary":"MODELLED_GEOMETRY != DIRECT_OBSERVATION; ROUTING != TRUTH"}

def install_organism_tools(mcp: Any, api: Any, clip: Callable[[str], tuple[str, bool]], root_repo: str) -> None:
    """Register read-only tools for the typed JANUS federated organism, ecology and spiral execution model."""

    @mcp.tool(name="janus.organism_map")
    def organism_map() -> dict[str, Any]:
        """Return JANUS topology, repository ecology and spiral/Tranception execution constitution with provenance."""
        catalog_commit = api.get_main_head(root_repo)
        topology = api.get_file(root_repo, "organism/JANUS_ORGANISM_v1.json", catalog_commit)
        execution = api.get_file(root_repo, "organism/JANUS_SPIRAL_TRANCEPTION_v1.2.json", catalog_commit)
        ecology = api.get_file(root_repo, "organism/JANUS_REPOSITORY_ECOLOGY_v1.3.json", catalog_commit)
        topology_content, topology_truncated = _parse_clipped_json(topology, clip)
        execution_content, execution_truncated = _parse_clipped_json(execution, clip)
        ecology_content, ecology_truncated = _parse_clipped_json(ecology, clip)
        # Preserve the historical base and expose the existing superseding delta.
        ecology_current = api.get_file(root_repo, "organism/JANUS_REPOSITORY_ECOLOGY_v1.4.json", catalog_commit)
        ecology_current_content, ecology_current_truncated = _parse_clipped_json(ecology_current, clip)
        return {
            "organism": "JANUS_FEDERATED_ORGANISM",
            "catalog_commit": catalog_commit,
            "topology": {
                "repo": topology["repo"],
                "path": topology["path"],
                "ref": topology["ref"],
                "sha": topology["sha"],
                "truncated": topology_truncated,
                "content": topology_content,
            },
            "execution": {
                "repo": execution["repo"],
                "path": execution["path"],
                "ref": execution["ref"],
                "sha": execution["sha"],
                "truncated": execution_truncated,
                "content": execution_content,
            },
            "ecology": {
                "repo": ecology["repo"],
                "path": ecology["path"],
                "ref": ecology["ref"],
                "sha": ecology["sha"],
                "truncated": ecology_truncated,
                "content": ecology_content,
            },
            "ecology_current": {
                "repo": ecology_current["repo"],
                "path": ecology_current["path"],
                "ref": ecology_current["ref"],
                "sha": ecology_current["sha"],
                "truncated": ecology_current_truncated,
                "content": ecology_current_content,
            },
            "boundary": "ORGANISM_MEMBERSHIP != AUTHORITY_INHERITANCE; SUBTISSUE_PARENT != AUTHORITY_INHERITANCE; SPIRAL_ASCENT != CLAIM_PROMOTION",
        }

    @mcp.tool(name="janus.eye_scene")
    def eye_scene(scene_id: str = "KUSTO_ZERO_NODE") -> dict[str, Any]:
        """Read an admitted public EYE spatial receipt with provenance; never dispatch or write."""
        return read_eye_scene(api, scene_id)

    @mcp.tool(name="janus.capability_evidence")
    def capability_evidence(capability: str) -> dict[str, Any]:
        """Look up one historical public capability by exact key; never authorize execution."""
        from .capability_evidence import lookup
        return lookup(api, root_repo, ORGAN_REPOS, capability)

    @mcp.tool(name="janus.spiral_pass")
    def spiral_pass(
        question: str,
        turn: int = 0,
        parent_state_hash: str | None = None,
        active_constraints: list[str] | None = None,
        evidence_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build a deterministic 5D JANUS spiral/Tranception packet. The host model performs the analysis; this tool does not invent evidence."""
        packet = build_spiral_pass_packet(question, turn, parent_state_hash, active_constraints, evidence_refs)
        packet["constitution"] = "organism/JANUS_SPIRAL_TRANCEPTION_v1.2.json"
        return packet

    @mcp.tool(name="janus.validate_spiral_transition")
    def spiral_transition(
        previous_state_hash: str,
        next_state_hash: str,
        state_change_reasons: list[str] | None = None,
    ) -> dict[str, Any]:
        """Gate a proposed spiral ascent. Repeated state hashes and unjustified novelty fail closed."""
        return validate_spiral_transition(previous_state_hash, next_state_hash, state_change_reasons)

    @mcp.tool(name="janus.search_organ")
    def search_organ(organ: str, query: str, max_results: int = 10, path_prefix: str | None = None) -> dict[str, Any]:
        """Search one allowlisted JANUS organ or explicitly bound private subtissue; arbitrary repositories are not accepted."""
        key, repo = _resolve_organ(organ)
        return {
            "organ": key,
            "repository": repo,
            "query": query,
            "results": api.search_code(repo, query, max_results, path_prefix),
            "boundary": ORGAN_BOUNDARIES[key],
            "private_binding": key in PRIVATE_ORGAN_ENVS,
        }

    @mcp.tool(name="janus.read_organ")
    def read_organ(organ: str, path: str, ref: str = "main") -> dict[str, Any]:
        """Read one text/JSON artifact from an allowlisted JANUS organ or bound private subtissue with exact provenance."""
        key, repo = _resolve_organ(organ)
        item = api.get_file(repo, path, ref)
        item["content"], item["truncated"] = clip(item["content"])
        item["organ"] = key
        item["boundary"] = ORGAN_BOUNDARIES[key]
        item["private_binding"] = key in PRIVATE_ORGAN_ENVS
        return item
