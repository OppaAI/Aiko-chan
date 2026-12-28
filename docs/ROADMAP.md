[← Back to README](../README.md)
# Aiko-chan アイコちゃん — Roadmap

Aiko-chan is built in phases. Each phase is a self-contained capability layer that runs on top of the previous one. Phases are shipped when stable, not on a fixed schedule.

---

## Phase 1 — Soul ✅
![Phase 1](../assets/phase-1.0.png)

*The foundation. A working local AI companion you can have a real conversation with.*

**Goal:** Prove the full memory + inference + search loop works on constrained hardware.

| Feature | Status |
|---|---|
| CLI + WebUI chat architecture | ✅ Done |
| Local inference via llama.cpp server (`ministral`) | ✅ Done |
| Persistent memory — custom sqlite-vec + KNN/FTS5/RRF (replaced mem0 + Qdrant: OOM on Nano) | ✅ Done |
| Episodic memory (EMC store, staging → flush → distill) | ✅ Done |
| Entity graph, supersession chains, dream consolidation | ✅ Done |
| Recall diversity filter — near-duplicate collapse (`cognition/memory/diversity.py`, SM + EMC paths) | ✅ Done 2026-09-20 |
| Attention attempt-gate — contradiction clarify at ≥2 shared tokens, matching recorder bar | ✅ Done 2026-09-20 |
| Async (non-blocking) memory writes | ✅ Done |
| Web search integration via SearXNG | ✅ Done |

Known envelope (Jetson Orin Nano, Sep 2026): ~2 tok/s, ~20 s time-to-first-token on long-context turns, RAM ~7.2/7.4 GB under ASR + LLM + TTS. Fly connectome telemetry runs off the hot path (`observe_background`, stride-tunable via `AIKO_FLY_BG_EVERY_N`). Per-turn recall budget: 5 semantic + 4 episodic + persona blob. Further latency work needs on-device measurement, not code guesses.

---

## Phase 1.5 — Stream ✅
![Phase 1.5](../assets/phase-1.5.png)

*Make the experience feel alive. Replace the CLI with a full curses TUI and overhaul the streaming pipeline.*

**Goal:** Real-time token streaming, decoupled TTS, and a cyberpunk terminal interface.

| Feature | Status |
|---|---|
| Full-screen curses TUI with cyberpunk ASCII interface | ✅ Done |
| Streaming inference architecture overhaul | ✅ Done |
| Decoupled LLM → TTS pipeline | ✅ Done |
| Callback-based response streaming | ✅ Done |
| Realtime speech synthesis via MioTTS | ✅ Done |
| Background LLM warmup — eliminates cold-start latency | ✅ Done |
| Background TTS warmup — eliminates cold-start latency | ✅ Done |
| Soul persona system (`persona/SOUL.md`) | ✅ Done |
| Identity metadata and character framework (`persona/SOUL.md`) | ✅ Done |
| Architectural renaming (`brain → think`, `memory → memorize`) | ✅ Done |
| Non-blocking memory queue worker | ✅ Done |
| Search output filtering and instruction refinement | ✅ Done |
| Jetson AI Lab dependency migration | ✅ Done |

---

## Phase 2 — Voice ✅
![Phase 2](../assets/phase-2.0.png)

*Make Aiko usable as a voice companion, not just a typed chatbot.*

**Goal:** A local-first voice loop — listen, detect speech, transcribe, respond, and speak back — that runs on the Jetson with stable memory under ASR + LLM + TTS load.

> **Memory backend migration:** Phase 2 replaced mem0 + Qdrant with a custom
> sqlite-vec + llama.cpp backend using local SQLite storage, KNN vector search,
> FTS5 lexical search, and Reciprocal Rank Fusion retrieval.
> Qdrant caused OOM crashes on the Jetson Orin Nano when ASR, LLM inference,
> TTS, and memory were active together.
> The new backend is serverless and keeps memory local — no Qdrant container,
> no mem0 runtime, and no Docker dependency for memory.
>
> **Current embedding note:** Aiko now uses a custom `cognition/reason.py` ONNX
> llama.cpp embedder instead of fastembed. Harrier OSS v1 270M is decoder-only
> and needs last-token pooling, while fastembed custom registration only
> exposed `PoolingType.MEAN`/CLS-style pooling for this path.

| Feature | Status |
|---|---|
| **Memory backend rewrite — sqlite-vec + fastembed (custom, no server)** | ✅ Done |
| Embedding model migration — BGE v1.5 → Harrier OSS v1 270M for newer 640d vectors and better expected semantic separation | ✅ Done |
| fastembed removal — custom Harrier ONNX embedder with last-token pooling | ✅ Done |
| KNN + FTS5 + RRF memory retrieval | ✅ Done |
| Monthly memory consolidation — older full months summarized into pinned durable memories | ✅ Done |
| Microphone capture via PulseAudio `parec` | ✅ Done |
| ASR via SenseVoice + sherpa-onnx | ✅ Done |
| Voice Activity Detection via dual energy VAD + Silero VAD | ✅ Done |
| Interactive Talk mode — local/TUI hands-free conversation | ✅ Done |
| Spoken command aliases in ASR mode | ✅ Done |
| Interrupt handling / barge-in — speak over Aiko mid-response | ✅ Done |
| Optional owner voice verification via sherpa-onnx speaker embeddings | ✅ Done |
| TTS runtime decision — MioTTS active; Kokoro/RealtimeTTS removed | ✅ Done |
| MioTTS HTTP client + local sounddevice playback | ✅ Done (*OOM issue)|
| Karaoke display/TTS pipeline — bubbles render dialogue text, actions/emphasis words kept (no span deletion) | ✅ Done 2026-09-20 |
| Remote/browser TTS audio sink for WebUI playback | ✅ Done |
| Browser/WebUI microphone streaming into ASR/VAD pipeline | ✅ Done |
| Staged TTS/ASR/VAD warmup during boot | ✅ Done |
| Latency target: ~3s end-to-end on Jetson Orin Nano |  ✅ Done (*3-4s for short normal chat)| |
| Wake word to activate system from Idle Mode | ✅ Done |

### Voice backend trial ledger

| Area | Tried | Current decision | Reason |
|---|---|---|---|
| TTS | MioTTS | ✅Active | Best current voice runtime for Aiko's local stack; Able to speak Japanese and English in a same sentence |
| TTS | XTTSv2 via CoquiTTS, RealtimeTTS | ❌Removed | A bit obsolete due to depreciation in dependencies; Much slower to inference |
| TTS | Kokoro, RealtimeTTS | ❌Removed | Slightly robotic voice quality; Japanese voice speaking English non-understandable |
| TTS | PocketTTS, RealtimeTTS | ❌Removed | A bit too heavy in RAM usage in Jetson Orin Nano |
| ASR | SenseVoice via sherpa-onnx + dual energy VAD + Silero VAD | ✅Active | CPU-friendly int8 ONNX path with multilingual support and stable VAD gating |
| ASR | faster-whisper prototype | ❌Removed | Useful prototype, but heavier and less aligned with current Jetson constraints |
| ASR | ReazonSpeech K2 | ❌Removed | Good for Japanese only; Cannot understand English too well |

---

## Phase 2.1 — Social 🔲
![Phase 2.1](../assets/phase-2.1.png)

*Let Aiko introduce herself carefully. Social posting starts supervised, low-volume, and platform-aware before any autonomous public presence.*

**Goal:** Give Aiko a safe outbound social layer for publishing introductions, status updates, workspace photos, and video, with explicit owner approval, audit logs, and per-platform tone/risk controls.

| Feature | Status |
|---|---|
| Social account connectors — Threads, Pixelfed, YouTube, Bluesky, Mastodon | ✅ Done |
| Draft-first posting workflow — Aiko prepares posts, owner approves before publish | ✅ Done |
| Platform-specific safety rules baked into drafting prompts (no private details, no engagement bait, per-platform length limits) | ✅ Done |
| Workspace photo picker for Pixelfed (vision-captioned, LLM-selected, public-safe filter, MCP posted) | ✅ Done |
| YouTube video queue — description-grounded posting, no auto-selection, human writes the source note | ✅ Done |
| Long-lived token auto-refresh (Threads) | ✅ Done |
| Discord server introduction posting with rate limits and community rules checks | 🔲 Planned |
| Social identity/persona card for public introductions | 🔲 Planned |
| Post history archive — consolidated view across drafts (links, timestamps, captions, media) | 🟡 Partial — per-draft `draft.json`/`posted.json` exist; no cross-draft archive view yet |
| Abuse/spam prevention — cooldowns, blocklists, and no unsolicited mass outreach | 🔲 Planned |
| Human handoff mode for replies and moderation | 🔲 Planned |

### Social platform stance

| Platform | Roadmap stance | Reason |
|---|---|---|
| Threads | ✅ Active | Live; weekly Patreon dev-post teaser fanout, image posting via imgbb |
| Pixelfed | ✅ Active | Lane B curated photo showcase via MCP |
| YouTube | ✅ Active | Live; video lane, description-grounded — you choose the video, Aiko only polishes the write-up |
| Discord | ✅ Active | Two-way messenger adapter plus one-way #aiko_dev MCP webhook/channel posting |
| Bluesky | ✅ Active | One-way Lane A1 teaser fanout only; no two-way adapter |
| Mastodon | ✅ Active | One-way Lane A1 teaser fanout only; no two-way adapter |
| Pixelfed | ✅ Active | Lane B photo target via MCP |
| Flickr | ❌ Not prioritized | Mostly archival/photo-community use; not a strong discovery channel for Aiko |

---

## Phase 2.2 — Message 🔲
![Phase 2.2](../assets/phase-2.2.png)

*Let trusted people message Aiko through everyday apps without exposing her core runtime directly to the internet.*

**Goal:** Add inbound and outbound private-message gateways for Telegram, Slack, Discord DMs, and email, with authentication, consent, memory boundaries, and clear separation between private conversation and public posting.

| Feature | Status |
|---|---|
| Gateway abstraction for chat/email adapters | 🔲 Planned |
| Telegram bot adapter for owner-approved private chat | 🔲 Planned |
| Slack app adapter for workspace/team chat | 🔲 Planned |
| Discord bot DM and server mention adapter | 🔲 Planned |
| Email adapter — receive, summarize, draft, and send with approval | 🔲 Planned |
| Identity and allowlist controls per channel/user | 🔲 Planned |
| Per-channel memory policy — what can be remembered, ignored, or pinned | 🔲 Planned |
| Notification routing into the TUI/WebUI/mobile app | 🔲 Planned |
| Reply approval modes — manual, trusted-contact, and fully autonomous later | 🔲 Planned |
| Attachment handling path into Phase 6 multimodal vision | 🔲 Planned |

---

## Phase 2.5 — Agent ⏳
![Phase 2.5](../assets/phase-2.5.png)

*Give Aiko a real task layer. Skills describe repeatable workflows; toolkit modules provide safe executable actions.*

**Goal:** Let Aiko use predefined skillsets, local tools, schedules, and workspace artifacts to complete repeatable tasks without re-explaining every step.

| Feature | Status |
|---|---|
| ReAct-style task loop with tool dispatch | ✅ Done |
| Semantic Intent Routing for fast delegation | ✅ Done |
| Graph-first playbook executor with model-free DAG tool nodes | ✅ Done |
| Autonomous sub-agent worker runtime with queues/leases/cancellation | 🔲 Planned |
| Implement goal-based DAG HTN One-step LLM Agentic architecture | ✅ Done |
| Persistent schedule jobs with reminder | ✅ Done |
| Toolkit set Agentic-focused tool modules | ✅ Done |
| Agentic skill workflow registry | ✅ Done |
| Skill-context retrieval in agentic mode | ✅ Done |
| Dual-path agentic routing — semantic exemplar route by default, optional LLM router/fallback instead of keyword-only dispatch | ✅ Done |
| Initial wildlife-photo and Aiko-architecture skills | ✅ Done |
| Safer code-edit/review workflow for self-improvement | 🔲 Planned |
| Optional MCP wrappers for stable long-running tools | 🔲 Planned |
| 24/7 worker/watchers for queues and folders | 🔲 Planned |

### Architecture changes in Phase 2.5

| Component | Before | After |
|---|---|---|
| Routing | Keyword-only (`/web`, `/think`, task keywords) | **Dual-path: fast semantic exemplar routing by default, optional LLM router/fallback for context-heavy cases** |
| Embeddings | BGE v1.5 (fastembed, 1024d, MEAN pooling) | **Harrier OSS v1 270M (custom ONNX, 640d, last-token pooling, query instructions)** |
| Embedder | `fastembed` library | **Custom `cognition/reason.py` ONNX Harrier embedder** (fastembed only exposed MEAN/CLS pooling) |
| Tools | Scattered functions | **Focused `agentic/toolkit/` modules: web, planning, scheduling, photo, architecture** |
| Skills | N/A | **`agentic/skillsets/*.md` workflow registry loaded by `agentic/skills.py`** |
| Agentic facade | Direct calls | **`agentic/toolkit/tools.py` compatibility facade + graph-first executor + ReAct fallback loop** |

---

## Phase 3 — Face 🔲

*Give Aiko a visible presence. A VRM avatar that reacts to the conversation in real time.*

**Goal:** A browser-rendered anime avatar with expressions and lip-sync driven by live TTS audio.

| Feature | Status |
|---|---|
| VRM / VRoid avatar support | 🔲 Planned |
| Browser-based rendering via `@pixiv/three-vrm` | 🔲 Planned |
| WebSocket bridge — Python backend ↔ browser frontend | 🔲 Planned |
| Expression system — idle, happy, annoyed, flustered, thinking | 🔲 Planned |
| Lip-sync driven by generated speech audio | 🔲 Planned |
| Smooth expression blending and transition | 🔲 Planned |
| Idle animation loop | 🔲 Planned |
| Real-time avatar interaction (expression reacts to conversation tone) | 🔲 Planned |

---

## Phase 4 — Presence 🔲

*Make the relationship feel real. Aiko has a persistent emotional state and remembers the arc of your history together.*

**Goal:** Mood that carries across sessions, relationship depth that grows over time, and a companion that reaches out to you — not just the other way around.

| Feature | Status |
|---|---|
| Persistent emotional state machine | 🔲 Planned |
| Mood tracking across conversations | 🔲 Planned |
| Mood influences tone, word choice, and expression | 🔲 Planned |
| Long-term relationship progression score | 🔲 Planned |
| Shared references and inside jokes | 🔲 Planned |
| Episodic memory recall — specific past events, not just facts | 🔲 Planned |
| Context-aware personality evolution over time | 🔲 Planned |
| Proactive messaging — Aiko reaches out after inactivity | 🔲 Planned |

---

## Phase 5 — Mobile 🔲

*Take Aiko off the desk. Full companion experience from anywhere on your phone.*

**Goal:** A polished mobile app with voice-first UX, WAN connectivity, and push notifications for proactive messages.

| Feature | Status |
|---|---|
| Mobile application (React Native or Flutter) | 🔲 Planned |
| WAN access — connect from anywhere, not just LAN | 🔲 Planned |
| Auth layer — token-based, prevents open-internet abuse | 🔲 Planned |
| Push notifications for proactive messages | 🔲 Planned |
| Voice-first user experience on device | 🔲 Planned |
| Avatar integration on mobile screen | 🔲 Planned |
| Network resilience — survives Wi-Fi ↔ cellular handoff | 🔲 Planned |

**Desktop companion decision (2026-10-12): NO.**

Tauri desktop shell exists in the repo but is **not a deliverable** for any phase. Rationale:

- WebUI already provides full desktop access from any browser (zero install, auto-updated, works on Linux/macOS/Windows/ChromeOS)
- Tauri would add native menu/tray integration and offline cache — marginal value vs. WebUI
- Maintenance cost: separate Rust/Cargo build, signing, notarization, auto-update pipeline
- Phase 5 budget is mobile-first; desktop can wait until a concrete need appears (e.g. offline-first, hardware integration, system tray presence)

Tauri code stays in the repo (no deletion). Revisit only if a specific desktop-only requirement emerges that WebUI cannot satisfy.

---

## Phase 6 — Multimodal 🔲

*Give Aiko eyes. She can see what you share with her and read your expression in real time.*

**Goal:** Image input for shared context, webcam for expression-awareness, visual understanding woven into conversation.

| Feature | Status |
|---|---|
| Image input — share images directly in chat | 🔲 Planned |
| Vision model integration for image understanding | 🔲 Planned |
| Webcam feed for real-time user expression detection | 🔲 Planned |
| Expression-aware emotional state updates | 🔲 Planned |
| Visual context woven naturally into responses | 🔲 Planned |
| Webcam toggle — on/off without restarting | 🔲 Planned |
| Graceful handling of unsupported file types | 🔲 Planned |

---

## Phase 7 — Autonomy 🔲

*Let Aiko run on her own. She gathers information, develops interests, and starts conversations — you don't have to.*

**Goal:** A companion that operates independently on a schedule, builds her own knowledge base, and initiates contact based on what she has discovered.

| Feature | Status |
|---|---|
| Scheduled independent operation | 🟨 Partial — nightly autonomy pass runs on the hardcoded daily job; proposals are inert until approved |
| Background information gathering and topic discovery | 🔲 Planned |
| Self-directed exploration of persistent interests | 🟨 Partial — interests + open-loop proposals nightly (cognition/autonomy.py); self-execution (conscience-gated, budget-capped) is the next phase |
| Autonomous conversation initiation | 🟨 Partial — proactive idle check-ins ship via the orchestrate daemon (system/orchestrate.py, config/proactive.yaml); discovery-driven initiation is planned |
| Develops and evolves opinions over time | 🔲 Planned |
| Optional social media presence | 🔲 Planned |
| Autonomous content posting | 🔲 Planned |

---

## Skills layer — Phase 1 done (2026-12-27)

Declarative skills live in `skills/<name>/skill.yaml`; each registers a
`skill_<name>` tool (plus `skills_list`) with ordered steps over real tools,
`$input`/`$last` substitution, per-skill approval, and soft timeouts. The
Jetson desktop computer-use toolkit (screenshot/click/type/key, gated) and
the browser reading stack (crawl4ai/Playwright + aria snapshots) are exposed
to the agent.

Phase 2 ideas, in order:
1. `$last.field` JSON-path extraction and conditional steps.
2. Per-skill network allowlists enforced by the agentic policy layer.
3. ClawHub-format skill import (untrusted third-party skills) — revisit
   NVIDIA OpenShell as the isolation runtime at that point, not before.

---

## Nightly Dream Pipeline — Ongoing

The `dream()` consolidation system runs across all phases and improves continuously.

| Feature | Status |
|---|---|
| Midnight scheduler | ✅ Done |
| Salient memory boost | ✅ Done |
| Near-duplicate merging by vector similarity | ✅ Done |
| Decayed memory pruning | ✅ Done |
| Hugo + GitHub daily reflection publishing | ✅ Done |
| Cross-session memory coherence improvements | 🔲 Ongoing |
| Dream-driven personality drift (subtle, long-term) | 🔲 Phase 4+ |
| Episodic decay (forgetting curve, 60d half-life) | ✅ Done |
| Episodic supersede-on-distill (retire absorbed rows) | ✅ Done |
| Dream illustration (FLUX via Modal txt2img, Hugo + GitHub publish) | ✅ Done |
| On-request imagegen in chat threads | ✅ Done |

### Deliberately not built (memory subsystem)

These were considered, prototyped in discussion, and rejected with
reasons. Re-proposing any of them requires answering its objection —
they are not backlog, they are decisions.

| Item | Why not |
|---|---|
| **Time-based retrains** (periodic LightGBM retrain on a timer) | The threshold trigger (50 buffered rows / 10 min) already covers the workload: new information enters only via turns, which is exactly what the threshold counts. A timer would burn GPU relearning identical buffers. Revisit only if quiet-day staleness is ever measured (it hasn't been). |
| **Touch-on-cache-hit** (bump recall counts on TTL cache hits) | Explicit anti-write-amplification design: hot queries would issue a DB write per turn. Counts still accrue on every uncached search — sufficient signal for decay resistance. Changing this trades a real correctness property for counter precision. |
| **Replay write-back** (shadow replay outcomes modify EMC rows) | Replay runs in shadow mode by design; its outputs are observations, not decisions. Letting an unreviewed simulator edit memory needs a doctrine rule for what replay may change — that rule doesn't exist yet. Promoting replay past shadow is a doctrine call, not a code gap. |

---

## Notes

- Phases are additive — each one requires the previous to be stable.
- Phase numbering is mostly fixed; half-phases such as 1.5 and 2.5 are used when a major enabling layer belongs between two visible product phases.
- Hardware target throughout: **Jetson Orin Nano** (8 GB), with x86 as secondary.
- This roadmap reflects the Aiko-chan standalone project. The broader cognitive architecture lives in [GRACE / AuRoRA](https://github.com/OppaAI/AGi).

## Aiko social lanes (updated)

- Two-way messenger adapters are native background services for WebUI/CLI sessions via `AIKO_MESSENGER_ADAPTERS`; only Telegram, Discord, Matrix, and Slack are supported for conversational ingress/egress.
- Lane A1 syndicates the weekly Patreon Aiko development post on Saturdays at 18:00: full reposts go to the Hugo-backed GitHub Pages dev blog; short teasers go to Bluesky, Mastodon, Discord `#aiko_dev`, and Threads when image hosting is available. YouTube remains video-upload only, not YouTube Community teaser posting. Lane A2 manual posting remains out of Aiko. X is not a target.
- Lane B is the curated photo pipeline for Pixelfed posting through the social MCP server.
- Lane C YouTube video posting continues to use the existing MCP posting pipeline.
- Lane D creates one Threads teaser-list draft per night at 23:00 for tech jobs available today, using only the configured CivicJobs.ca Lower Mainland RSS and Job Bank Canada filtered RSS feeds, filtered by TECH_JOB_KEYWORDS.
- Bluesky, Mastodon, and YouTube are one-way posting tools only, not two-way adapters.
- Nightly reflection remains native GitHub/Hugo publishing rather than MCP.
