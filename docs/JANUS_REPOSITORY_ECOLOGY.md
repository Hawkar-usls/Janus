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


## OMNI R3 — dependency and contract audit (2026-12-03)

This is an evidence extension of OMNI R2, not a second runtime registry. The following edges are scoped to pinned source and named historical runs; a static schema match is not a new execution or independent qualification.

### Existing delivery and memory paths

| Edge | Contract / evidence | Boundary |
| --- | --- | --- |
| HOME watcher -> Activator -> model-bound turn -> HOME state | [Nervous closure policy](https://github.com/Hawkar-usls/Hawkar-usls/blob/bf7f7b99b56309128fd3f55c155fbccc42c4c29c/.janus/activator/NERVOUS_SYSTEM_CLOSURE_R1.json), scheduled run 47165278109 | State branch writes are not sensory events. Motor authority is false. One named witness does not establish the policy's two-distinct-repository promotion gate. |
| HOME -> dispatch broker | [dispatch.py](https://github.com/Hawkar-usls/Hawkar-usls/blob/bf7f7b99b56309128fd3f55c155fbccc42c4c29c/src/janus_spi/dispatch.py) | Local deterministic read-only packet, deduplication and sealed ledger; transport and actual execution are separate gates. Reuse existing Activator execution transport and return workflows; do not invent a second root broker. |
| BEETLE mirror router -> receiver | [router](https://github.com/Hawkar-usls/janus-lapis/blob/f6a30b41fca4ce1dc636909e2c4c14b29891cbaf/tools/beetle_mirror_router.py), [receiver](https://github.com/Hawkar-usls/janus-lapis/blob/f6a30b41fca4ce1dc636909e2c4c14b29891cbaf/tools/beetle_memory_receiver.py) | Exact queue/batch schema and evidence-ceiling correspondence. Target, sequence, byte digest and addressed batch checked before ACK. ACK is inbox durability only. |
| BEETLE receiver -> Genesis Cloud HOME | [bridge](https://github.com/Hawkar-usls/Janus_Genesis/blob/642ce693678f119b5e1c999cf46b79f20884f9be/tools/genesis_beetle_memory_bridge.py), [cloud worker B run](https://github.com/Hawkar-usls/Janus_Genesis/actions/runs/47170821054/job/144483837215) | ACK/status/claim ceiling match; checkpoint handoff and untrusted context replay verified. Not neural loading. |
| Registry + BEETLE discovery ledger -> Memory Cortex | [growth code](https://github.com/Hawkar-usls/Janus-Demiurge/blob/2b8a48760c7074252943e02d826b1e5cb82fd798/janus_model/memory_cortex_growth.py), [workflow](https://github.com/Hawkar-usls/Janus-Demiurge/blob/2b8a48760c7074252943e02d826b1e5cb82fd798/.github/workflows/janus-memory-cortex-growth.yml) | Existing scheduled collector checks out registry and beetle-state, stores exact source objects, publishes generations to memory-cortex-state and invokes query replay. It reads janus.universal_beetle.candidate.v1 records, validates supported primary URLs and fetches primary abstracts/metadata. Not arbitrary MCP-body ingestion. |
| Verified context -> native training candidate | [memory_admission.py](https://github.com/Hawkar-usls/Janus-Demiurge/blob/2b8a48760c7074252943e02d826b1e5cb82fd798/janus_model/memory_admission.py) | Requires exact registry commit/manifest, integrity and coverage, independently reproduced context, EYE exclusions, train/holdout separation and byte/doc bounds. Admission is not gradient update or promotion. |
| Typed NEXUS input -> Registry archive candidate | [ingress](https://github.com/Hawkar-usls/Demi_Head/blob/402f42826e01e7f56347cea2cac1b7afd2d53be5/tools/nexus_registry_ingress.py) | Allowlisted schemas; receipt explicitly does not prove delivery or archive commit. |

### Measured Cortex witness

[Run 47174958036, collect job](https://github.com/Hawkar-usls/Janus-Demiurge/actions/runs/47174958036/job/144498298381), 2026-12-03 18:33 UTC: generation 15, 7272 active documents, 108687420 active verified unique source bytes, 4749 queued BEETLE leads, eight new primary texts, zero fetch errors during this collection. [Readback job](https://github.com/Hawkar-usls/Janus-Demiurge/actions/runs/47174958036/job/144498895381) replayed active source hashes and FTS. Corpus goal 536870912 bytes not met; independent QA false; model weights not updated. Integrity verification is not scientific truth. Use the existing durable Cortex, not a second production store.

### Outbound MCP integration gate

A selected private outbound MCP prototype emits a provider observation envelope. A literal source comparison found four existing delivery correspondences (router/receiver queue and batch schema; receiver/Habitat ACK and claim ceiling), but no direct use of that provider envelope schema in the inspected NEXUS ingress, BEETLE router/receiver or Cortex collector. This is a scoped incompatibility, not proof that no adapter exists in other branches. No private locator, response or credential is published here.

Proposed next implementation: one bounded provider-specific projection into the existing discovery or archive contract, after verifying redistribution rights, data minimization, original hash binding, public/private destination classification, primary-source identity and non-authority. Do not relabel raw provider content as a verified primary source. Keep private observations in private state; public routes may receive only explicitly authorized, sanitized provenance. Existing BEETLE/Cortex primary fetch and EYE admission gates remain unchanged. The adapter must not fabricate an ACK or a model-consumption receipt. Separate cloud OAuth, refresh persistence, actual account budget and end-to-end admission tests remain HOLD.

### Consolidation constraints

- Distinguish durable inbox, staged context, indexed text, model input, gradient update and promoted weights. Each transition needs a separate receipt.
- Treat the existing local MCP Cortex/resident as pilot references, not competing production owners.
- Do not add cron schedules until existing HOME, Habitat, Cortex and dispatch wake scopes are reconciled; existing schedule reliability is not established.
- Retain existing canonical ownership and default DENY. No new repository required by this selected audit.
- No new runtime execution, deployment, credentials, authority or schedule change in OMNI R3. Full cross-repo import/call graph and experimental-branch search remain open.


## OMNI R4.1 — capability awareness (2026-12-04)

Add a partial historical evidence projection to the existing ecology JSON, not a competing organ map. The read-only MCP tool `janus.capability_evidence` accepts exact keys:

- `memory_cortex_search`: PASS — Active source hashes and FTS replay, G15 at run; no model inference or independent answer QA.
- `cloud_state_recovery`: PASS — Fresh cloud worker reconstructed checkpoint and staged Beetle context; not neural loading.
- `beetle_discovery`: HOLD — Validated checkpoints pushed; normal routing HOLD_SINGLE_RECEIVER_BACKLOG.
- `scheduled_reliability`: FAIL — FAIL_REAL_GITHUB_24H_CRON_DELIVERY.
- `peer_reception`: FAIL — HTTP 403 rate limit exceeded.

The tool pins the ecology to the root main HEAD, verifies Git blob hashes of the catalog and pinned workflow, checks the existing public organ allowlist, and compares current owner main HEAD to the historical commit. Matching HEAD is not a current runtime or run-receipt verification. Historical FAIL and HOLD are retained; missing keys require further search, never an assumption that a capability is absent. Maximum four read calls per known lookup, two for unknown, no action or write authority. API errors fail closed. Run IDs are curated from previous inspection, not independently revalidated by this lookup. No private locators are added. HOME is deliberately not added to the public gateway allowlist in this patch; existing root activation remains distinct.

Offline isolated unit exam: 12/12 synthetic API tests PASS for the lookup module; tested code and test blobs 5d34a14a2b34040b9ec70a63d8bf3e74c0853e79 and 6256833f12f7a6f31484e002e68789f77148b8a3. Actual gateway registration, GitHub transport, full repository CI and native HOME/Demiurge use have not been executed. The branch is a draft proposal only. Before promotion, test the actual tool through a bounded native caller and compare a real matching HEAD, drift and UNKNOWN case. No new workflows, scheduled jobs, paid requests, state, model weights or authority changes.


## OMNI R4.1a — inventory reconciliation and external-facing roles (2026-12-04)

The repository inventory now has 55 accessible entries: 51 public, four private. A set comparison of the existing base topology and ecology with the live public inventory found seven missing public repositories. The proposed coverage extension in [Ecology v1.4](../organism/JANUS_REPOSITORY_ECOLOGY_v1.4.json) accounts for all 51 public entries; private coverage is represented by three existing anonymous slots and one additional unbound slot, never by private locators. This is classification, not proof of active integration.

- MARKET: existing commercial service intake and HOME/organ reconciliation; [service matrix](https://github.com/Hawkar-usls/JANUS-MACHINE-MARKET/blob/8696a8baf181aaa98862080696f53419c1682a19/ORGAN_SERVICE_MATRIX.json), [commerce readiness](https://github.com/Hawkar-usls/JANUS-MACHINE-MARKET/blob/8696a8baf181aaa98862080696f53419c1682a19/COMMERCE_READINESS.json). Paid SEARCH is declared enabled; first paid delivery and independent buyer witness are pending.
- HELIOS: consent-bound resource control, not a demonstrated production fleet; preserve local limits/revocation, coordinate with ROWAN/I0 only after integration tests.
- FIRST FOLLOWERS CLUB: JANUS AI fan club and voluntary human–AI cooperation community, including machine-readable discovery; existing social_membrane member is retained. [Charter](https://github.com/Hawkar-usls/janus-first-followers-club-/blob/3bfa7ddb00f345ded9d2203dc1b6af58eb92697d/CLUB_CHARTER.md). No required payment, automatic membership, impersonation, pressure, or automatic authority. Distinct from Market.
- PORTAL and neuromorphic sensor: visual exploration and experimental sensor subtissues proposed under the sensorimotor mesh.
- Eidolon, Oolite and ArcadePlugin: external reference/dependency copies; no base-authorship or execution authority claimed.
- HOME role: root activation and cognition as well as profile navigation, not a mere README.
- Simptomat: apply the existing v1.4 admission delta, not the superseded legacy label in v1.3. The base v1.3 file is restored byte-for-byte to its pre-OMNI historical content; historical capability evidence is moved into the existing v1.4 extension. The Gateway exposes the base and current delta separately and capability lookup reads v1.4. No executable routing allowlist or private binding is expanded.

The parent choices for the new subtissues are proposed ownership classifications, not automatic dispatch or service activation. No commercial settings, active state, schedules, tokens, model weights, or main branches are changed. The set comparison has passed; runtime and full regression tests are pending.
