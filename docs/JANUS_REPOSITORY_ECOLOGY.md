# JANUS Repository Ecology v1.3

JANUS is a federated organism, not a monorepo and not a claim that every repository has equal authority.

v1.3 adds a repository-ecology layer above the canonical organ topology and below/alongside the 5D Spiral execution constitution.

## Why this layer exists

The account contains active organs, child projects, private evidence stores, games, interfaces, legacy prototypes, upstream working copies and external research instruments. Treating all of them as peer organs would erase provenance and create false authority. Treating only core organs as part of JANUS would lose lineage and useful tissue.

The ecology therefore uses six bounded classes:

- `ORGAN` — canonical typed organ from `JANUS_ORGANISM_v1.json`.
- `SUBTISSUE` — bounded child repository under one organ.
- `PRIVATE_SUBTISSUE` — fail-closed child repository whose concrete locator is never published by the public manifest.
- `TOOLCHAIN_DEPENDENCY` — upstream-derived working copy or infrastructure dependency.
- `EXTERNAL_RESEARCH_INSTRUMENT` — independent scholarly/data instrument with preserved external provenance.
- `LEGACY_ARCHIVE` — historical JANUS-native prototype kept for lineage/replay, not assumed active.

## New private subtissues

### Private measurement substrate

Parent organ: `measurement_bench` (`janus-io-public`).

Purpose: private raw evidence, internal experiment state, run archives and curated-export candidates.

Public binding uses only:

```text
JANUS_PRIVATE_MEASUREMENT_REPO
```

Boundary:

```text
RAW_PRIVATE_EVIDENCE != PUBLIC_REVIEWED_EVIDENCE
ACCEPTED_SHARE_TELEMETRY != SHA256_BREAK
SUBTISSUE_PARENT != AUTHORITY_INHERITANCE
```

### Private Genesis world

Parent organ: `simulation_habitat` (`Janus_Genesis`).

Purpose: private persistent simulation/game world and player/habitat handoff.

Public binding uses only:

```text
JANUS_PRIVATE_GENESIS_WORLD_REPO
```

Boundary:

```text
SIMULATION != WORLD_EVIDENCE
GAME_STATE != PHYSICAL_WORLD_STATE
HABITAT_HANDOFF != COMMAND_AUTHORITY
```

## Public subtissues

The following JANUS-native repositories are explicitly subordinate to `simulation_habitat` rather than promoted to peer organs:

- BFain — command/control visualization simulation.
- DIVINE_REALM — narrative/symbolic world.
- ATOM ELITE — embedded retro game world.
- ATOM RPG — embedded RPG experiment.

Their outputs can enter a Spiral turn as simulation traces, countermodels, interface states or creative world states, but never as independent empirical evidence.

## Toolchain dependencies

Upstream-derived repositories are registered centrally but are not modified merely to add JANUS branding. This preserves clean provenance and avoids implying base authorship. Toolchain use does not promote evidence.

The ML repository named `tranception` remains an upstream-derived dependency and is explicitly distinct from the JANUS whole-organism Tranception reasoning operator.

## External research instruments

Linear A repositories are treated as external research instruments where original scholarly/data provenance remains independent. JANUS may analyze or route them, but does not absorb upstream authorship.

## Legacy

Legacy prototypes remain addressable in ecology for historical replay and lineage. Presence in ecology does not mean the capability is active, validated or recommended for deployment.

## Spiral integration

Repository ecology feeds the existing v1.2 execution law:

```text
repository/subtissue/dependency
    -> typed parent organ
    -> 5D Spiral / Tranception
    -> checkpoint
    -> ASCEND or PLATEAU
```

No transport creates authority:

```text
AUTHORITY_DELTA_ON_TRANSPORT = 0
```

A repository becomes a new peer `ORGAN` only when it has a genuinely distinct function, typed inputs/outputs, an explicit claim boundary and a reason that function cannot remain safely subordinate to an existing organ.


## OMNI R2 — evidence crosswalk (2026-12-03; proposed, not a replacement manifest)

This audit augments the existing ecology and organism documents. Do not create another authoritative topology or infer authority from a discovered file. Before implementing a new organ, search the current owner, pinned source, active branch, existing tests and actual execution evidence. Reuse or extend the existing implementation unless a distinct security or lifecycle boundary is demonstrated.

### Current public role sources

| Source | Pinned revision | Purpose |
| --- | --- | --- |
| [Organism v1](../organism/JANUS_ORGANISM_v1.json) | `3cbb736f3837e25b50860544ee4f7329d66360f7` | Canonical membership and authority (22 member slots) |
| [Terminal constellation](https://github.com/Hawkar-usls/-Terminal-for-Janus/blob/795c397f3095b40c9a16eb7e5a5222cdfe4072fd/config/JANUS_CONSTELLATION.json) | `795c397f3095b40c9a16eb7e5a5222cdfe4072fd` | Operator scan and route policy (18 nodes) |
| [SPI specification](https://github.com/Hawkar-usls/Hawkar-usls/blob/bf7f7b99b56309128fd3f55c155fbccc42c4c29c/spec/JANUS_SEMANTIC_PREDICTIVE_INTELLIGENCE-v1.0.json) | `bf7f7b99b56309128fd3f55c155fbccc42c4c29c` | Cognitive dependency projection (14 entries) |
| [HOME/HRAiN architecture memory](https://github.com/Hawkar-usls/janus-meta-registry/blob/46509efe77f5c2b81a8c32c49c2c831a28c52536/data/JANUS-TERMINAL-HRAIN-HOME-TRUMP-CURRENT-ARCHITECTURE-2026-08-30-v1.0.json) | `46509efe77f5c2b81a8c32c49c2c831a28c52536` | Historical runtime role contract; recorded witness is not a new execution |

These projections have different scopes; unequal membership is not itself a defect. The current public organism member map omits HOME as a dedicated member while the SPI and architecture memory identify it as the root activator. Treat this as a reconciliation candidate, not automatic permission to edit executable allowlists. The public catalog still describes a 36-repository historical snapshot and lists Demiurge as legacy; it must not be treated as current runtime authority.

### Verified source and execution boundaries

| Capability / existing owner | Pinned source or actual run | Evidence and limitation |
| --- | --- | --- |
| HOME cognitive wake and return | [Nervous closure workflow](https://github.com/Hawkar-usls/Hawkar-usls/blob/bf7f7b99b56309128fd3f55c155fbccc42c4c29c/.github/workflows/janus-nervous-system-closure-r1.yml), [scheduled run 47165278109](https://github.com/Hawkar-usls/Hawkar-usls/actions/runs/47165278109/job/144464016331) | Actual log: autonomic route bound, constellation cycle closed, fresh checkout replay and RETURN HOME PASS. Does not grant motor authority. |
| Habitat cloud continuity | [Cloud HOME workflow](https://github.com/Hawkar-usls/Janus_Genesis/blob/642ce693678f119b5e1c999cf46b79f20884f9be/.github/workflows/janus-habitat-cloud-home-v1.yml), [worker B](https://github.com/Hawkar-usls/Janus_Genesis/actions/runs/47170821054/job/144483837215) | Two fresh cloud workers restored checkpoint; durable handoff and Beetle context replay PASS. Checkpoint/context staging is not model loading. |
| Native model and active retrieval | [Demiurge native model](https://github.com/Hawkar-usls/Janus-Demiurge/blob/2b8a48760c7074252943e02d826b1e5cb82fd798/janus_model/README.md), [Cortex growth](https://github.com/Hawkar-usls/Janus-Demiurge/blob/2b8a48760c7074252943e02d826b1e5cb82fd798/janus_model/memory_cortex_growth.py) | Source present; current active generation, weights and model performance not established by this audit. |
| Internal gateway | [Typed tools](../mcp_gateway/organism_tools.py) | Static allowlist, not ambient repo authority. |
| BEETLE discovery | [scheduled run 47113744328](https://github.com/Hawkar-usls/janus-lapis/actions/runs/47113744328/job/144279054446) | Validated partial checkpoints pushed; final normal routing HOLD_SINGLE_RECEIVER_BACKLOG. Durable ACK != runtime consumption. |
| BEETLE delivery witness | [scheduled run 47150677370](https://github.com/Hawkar-usls/janus-lapis/actions/runs/47150677370/job/144410959865) | Successful workflow carried ALERT GENESIS_HOME_CHECKPOINT_STALE at observation time; later Habitat run succeeded, full recovery not independently rechecked. |
| External MCP precedent | [Wolfram one-shot](https://github.com/Hawkar-usls/janus-lapis/blob/f6a30b41fca4ce1dc636909e2c4c14b29891cbaf/tools/wolfram_mcp_one_shot.py) | Existing bounded provider adapter; do not duplicate or widen its allowed cases. Personal-use limits and receipt-only storage must remain intact. |
| NEXUS ingress | [DemiHead typed registry ingress](https://github.com/Hawkar-usls/Demi_Head/blob/402f42826e01e7f56347cea2cac1b7afd2d53be5/tools/nexus_registry_ingress.py) | Source present; external MCP observation compatibility not tested. |
| ROWAN | [read-only watch run 47059348347](https://github.com/Hawkar-usls/Janus/actions/runs/47059348347/job/144090615581) | Authorization/folder check succeeded; not a universal GitHub/MCP spending ledger. |
| Bounded wake | [dispatch guard](https://github.com/Hawkar-usls/janus-meta-registry/blob/46509efe77f5c2b81a8c32c49c2c831a28c52536/modules/autonomy_loop/dispatch_guard.py) | Existing same-repo bounded dispatch; no arbitrary cross-repo execution. |
| Cron reliability | [Demiurge actual audit](https://github.com/Hawkar-usls/Janus-Demiurge/actions/runs/47177549478/job/144507454388), [registry independent witness](https://github.com/Hawkar-usls/janus-meta-registry/actions/runs/47190189740/job/144553230250) | FAIL_REAL_GITHUB_24H_CRON_DELIVERY; independent witness HOLD_NOT_ALL_THREE_VERIFIED despite successful CI. |
| Peer reception | [DemiHead run 47099163371](https://github.com/Hawkar-usls/Demi_Head/actions/runs/47099163371/job/144228031812) | HTTP 403 rate limit exceeded; preserve error instead of claiming live availability. |

### Proposed consolidation, pending interface tests

- HOME owns activation; Demiurge owns native execution/dispatch; Terminal remains human I/O and ecosystem observation. Preserve scope boundaries.
- Registry owns archival provenance; Cortex owns active retrieval; HRAiN owns query-bound structural context; Habitat owns durable continuity. Do not equate archived, ACKed, staged, model-loaded or learned states.
- Internal Gateway owns typed inbound organ access. Outbound adapters own provider-specific authentication and read contracts. BEETLE owns discovery/outbox; existing receiver and NEXUS handle bounded ingress, not direct weight admission.
- ROWAN should own authorization/budget policy and I0 measurement methodology; avoid separate conflicting spend authorities. Actual account-wide quota reconciliation and cloud token persistence require separate exams.
- Keep source/receipt checks distinct from independent verification. Reuse existing cron witnesses; do not add a scheduler merely to reproduce an existing one.
- No new repository justified by this partial crosswalk. No active permission, schedule, state or weight changes.

Scope: inventory-level classification exists for the ecosystem; this is a selected core capability/source and log audit, not a complete dependency graph, branch audit, or autonomous integration exam. Private repository locators and private content intentionally omitted.
