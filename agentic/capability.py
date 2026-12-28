"""
agentic/capability.py

Capability routing for Aiko's agentic tool loop.

A capability holds no content of its own — it's a lookup that says, for a
given turn, which tool-schema domains should reach the LLM, plus the turn
policy (system overlay, max_iter, research_budget) that used to live in a
second, hand-maintained table in agentic.py. Capability is now the single
source of truth for all of that; agentic.py just calls resolve_handoff()
and applies the result. Prose retrieval (wiki/skill excerpts) is untouched
and still goes through wiki_context_for / skill_context_for exactly as
before. This module only narrows the `tools=` list passed to
chat.completions.create(), which used to be the full fixed _TOOL_SCHEMAS
set on every single turn regardless of what the turn needs.

Safe-by-default: if no capability matches, or embedding fails, the full
tool list is returned unchanged — this can only narrow, never break, an
existing turn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import OrderedDict
from pathlib import Path
from typing import Protocol
import json
import re
import tempfile
import threading

import numpy as np

from cognition import reason


class Embedder(Protocol):
    def embed_query(self, text: str, instruct: str = "") -> object: ...


_CAPABILITY_INSTRUCT = "Which capability/tool domain applies to this task?"
_CAPABILITY_THRESHOLD = 0.35


@dataclass(frozen=True)
class Capability:
    id: str
    triggers: tuple[str, ...]        # full example phrases for semantic/keyword match
    tool_domains: tuple[str, ...] = ()
    system_overlay: str = ""
    max_iter: int | None = None          # None -> use global MAX_AGENT_ITER
    research_budget: int | None = None   # None -> use global AGENT_RESEARCH_MAX_CALLS


@dataclass(frozen=True)
class HandoffProfile:
    """Resolved turn policy for one or more matched capabilities."""

    tool_domains: frozenset[str]
    system_overlay: str
    max_iter: int
    research_budget: int
    capability_ids: tuple[str, ...]


# Tool domains and turn policy are derived from the central registry / this
# module. Kept in Python since these are code-level capability -> domain
# mappings, not user-editable data.
from agentic.registry import registry
from system.log import get_logger

log = get_logger(__name__)

_CAPABILITY_TOOL_DOMAINS: dict[str, tuple[str, ...]] = {
    "research": ("research", "kb", "reports"),
    "scheduling": ("scheduling",),
    "kb_proposal": ("kb", "skills"),
    "photo": ("photo", "social"),
    "repo": ("repo", "skills", "reports"),
    "job_hunt": ("jobs", "social"),
    "social": ("social", "email"),
    "it_ops": ("it_ops",),
    "note_taking": ("planning", "note"),
    "weather": ("weather", "research"),
    "coding": ("coding", "codebase", "repo", "self_improve"),
    "everyday": ("everyday", "scheduling"),
    "multi_agent": ("multi_agent", "research"),
}

# Per-capability system overlay injected into the agentic system prompt
# when that capability is matched. Empty string -> no overlay contribution.
_CAPABILITY_SYSTEM_OVERLAYS: dict[str, str] = {
    "research": "Research thoroughly, cite evidence, then synthesize.",
    "scheduling": "Prefer schedule/reminder tools and confirm persisted ids.",
    "kb_proposal": "Write durable knowledge through learn_knowledge or proposal artifacts; do not edit trusted wiki/skills directly.",
    "photo": "Use photo workspace tools first; posting requires approval.",
    "repo": "Inspect repository files before proposing code or architecture changes.",
    "job_hunt": "Prefer job-hunt tools; social posting still requires approval.",
    "social": "Draft/post social content only under explicit request and approval gates.",
    "it_ops": "Run read-only diagnostics and report findings; propose fixes but never apply them unprompted.",
    "note_taking": "Persist notes and checklists via save_note/create_checklist; confirm the saved location.",
    "weather": "Use aurora_forecast only for space weather. For a local forecast, look up the place and date.",
    "coding": "Inspect existing code before patching and show the diff. For a new Playground script call "
              "repo_write_file(relative_path='work/<goal>/main.py', content=source) FIRST. "
              "Run the saved script with sandbox_run only after the write succeeds. "
              "When the user requests OpenCode output in Aiko-Playground, call opencode_coder with playground_path.",
    "everyday": "Use local tools for precise calculations, dates, times and CSV statistics. "
                "Never guess missing column names or time zones. Only save a note when asked.",
    "multi_agent": "Delegate to subagent teams for parallel investigation; combine their findings into one answer.",
}

# Per-capability turn caps. Omitted / None -> fall back to the global
# MAX_AGENT_ITER / AGENT_RESEARCH_MAX_CALLS default passed into
# resolve_handoff() by the caller.
_CAPABILITY_MAX_ITER: dict[str, int] = {
    "scheduling": 4,
    "social": 5,
    "job_hunt": 6,
    "photo": 6,
    "kb_proposal": 5,
    "it_ops": 6,
    "note_taking": 4,
    "weather": 4,
    "coding": 8,
    "repo": 16,
    "everyday": 5,
    "multi_agent": 8,
}

_CAPABILITY_RESEARCH_BUDGET: dict[str, int] = {
    "scheduling": 0,
    "social": 0,
    "repo": 0,
    "job_hunt": 1,
    "photo": 0,
    "kb_proposal": 1,
    "it_ops": 0,
    "note_taking": 0,
    "weather": 1,
    "coding": 0,
    "everyday": 0,
    "multi_agent": 1,
}


def _load_capability_triggers() -> dict[str, tuple[str, ...]]:
    """Load capability triggers from JSON file (full example phrases for embedding)."""
    path = Path(__file__).resolve().parent / "router" / "capability_prompts.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: tuple(v) for k, v in data["capabilities"].items()}


_TRIGGERS = _load_capability_triggers()

CAPABILITIES: dict[str, Capability] = {
    cap_id: Capability(
        id=cap_id,
        triggers=_TRIGGERS[cap_id],
        tool_domains=_CAPABILITY_TOOL_DOMAINS[cap_id],
        system_overlay=_CAPABILITY_SYSTEM_OVERLAYS.get(cap_id, ""),
        max_iter=_CAPABILITY_MAX_ITER.get(cap_id),
        research_budget=_CAPABILITY_RESEARCH_BUDGET.get(cap_id),
    )
    for cap_id in _TRIGGERS
}


def resolve_handoff(
    cap_ids: list[str],
    *,
    default_max_iter: int,
    default_research_budget: int,
) -> HandoffProfile:
    """Resolve matched capability ids into one turn policy.

    Unknown ids are dropped silently (mirrors the old filtered_tool_schemas
    behavior). Multiple matched capabilities combine as: union of tool
    domains, newline-joined overlays (in CAPABILITIES iteration order via
    cap_ids order), and the MIN of any per-capability max_iter/research_budget
    override versus the running default — i.e. the most restrictive
    capability wins, never the most permissive.
    """
    valid = [cid for cid in cap_ids if cid in CAPABILITIES]
    domains: set[str] = set()
    overlays: list[str] = []
    max_iter = default_max_iter
    research_budget = default_research_budget
    for cid in valid:
        cap = CAPABILITIES[cid]
        domains.update(cap.tool_domains)
        if cap.system_overlay:
            overlays.append(cap.system_overlay)
        if cap.max_iter is not None:
            max_iter = min(max_iter, cap.max_iter)
        if cap.research_budget is not None:
            research_budget = min(research_budget, cap.research_budget)
    return HandoffProfile(
        tool_domains=frozenset(domains),
        system_overlay="\n".join(overlays),
        max_iter=max_iter,
        research_budget=research_budget,
        capability_ids=tuple(valid),
    )


# High-signal keyword fallback for environments where the embedder is
# unavailable (tests, degraded boots, or cold startup failures). The old
# fallback only matched full exemplar phrases, which often missed obvious
# asks like "remind me at 9" or "inspect this repo" and then sent every
# tool schema to ReAct. These terms keep common turns narrowed without
# blocking ambiguous turns: if nothing matches, filtered_tool_schemas() still
# receives an empty list and returns all tools.
_CAPABILITY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "research": ("research", "search", "look up", "latest", "current", "source", "cite", "benchmark", "investigate"),
    "scheduling": ("schedule", "remind", "reminder", "alarm", "wake me", "ping me", "recurring", "daily", "weekly"),
    "kb_proposal": ("remember this", "store this", "learn this", "knowledge base", "add to wiki", "save this insight"),
    "photo": ("photo", "photos", "image", "images", "camera", "ingest", "inbox"),
    "repo": ("repo", "repository", "source file", "codebase", "refactor", "debug", "patch", "implement", "unit test"),
    "job_hunt": ("job", "jobs", "job boards", "role", "remote", "hiring"),
    "coding": ("python", "coding", "write code", "write a script", "implement", "patch", "debug", "refactor",
               "sandbox", "playground", "opencode", "pytest", "unit tests", "unit test", "run tests", "fix a bug"),
    "it_ops": ("disk space", "disk usage", "free memory", "ram usage", "system health", "cpu usage",
               "large files", "running processes", "system logs", "service status", "docker containers"),
    "note_taking": ("save a note", "take a note", "make a note", "write a note", "checklist", "take notes"),
    "everyday": ("convert", "translate", "translation", "summarize", "summarise", "unit conversion",
                 "calculate", "percent of", "time zone", "timezone", "what time", "days between",
                 "days after", "days before", "csv file", "csv summary", "summarize csv",
                 "summarise csv", "analyze csv", "analyse csv", "spreadsheet file",
                 "spreadsheet summary", "my spreadsheet", "this spreadsheet"),
    "weather": ("weather", "forecast", "northern lights", "aurora forecast"),
    "multi_agent": ("multi agent", "agent team", "delegate to agents", "subagents", "parallel agents"),
    "social": ("telegram", "discord", "slack", "matrix message", "youtube", "threads", "bluesky", "mastodon", "pixelfed", "post", "publish", "social",
               "email", "mail", "protonmail", "inbox", "send a message", "send an email", "send an email to", "send a message to"),
}


_AMBIGUOUS_SINGLE_WORD_KEYWORDS: frozenset[str] = frozenset({
    # These words frequently appear in unrelated requests (for example
    # "daily news" or "postmortem notes"). Let stronger phrase or companion
    # keyword signals route those turns instead of narrowing the tool list on
    # one broad token.
    "daily", "weekly", "post", "source", "remote",
})


def _term_matches(text: str, term: str) -> bool:
    """Return True when a keyword term matches on token/phrase boundaries."""
    folded_term = term.casefold().strip()
    if not folded_term:
        return False
    if " " not in folded_term and folded_term in _AMBIGUOUS_SINGLE_WORD_KEYWORDS:
        return False
    parts = re.findall(r"[\w']+", folded_term)
    if not parts:
        return False
    pattern = r"(?<![\w'])" + r"\W+".join(re.escape(part) for part in parts) + r"(?![\w'])"
    return re.search(pattern, text) is not None


def _capability_text_matches(text: str, terms: tuple[str, ...]) -> bool:
    return any(_term_matches(text, term) for term in terms)


# A local file action ("total the amount column in sales.csv and email
# it") must select everyday even inside a compound social request, so
# csv_summary survives domain filtering. Bare topic words must not:
# "research the latest spreadsheet software" is research, not a local
# file operation. Match a named data file, or an action verb applied
# to a csv/spreadsheet, never the topic word alone.
# The filename alternative must not retry inside one dotted token:
# (?<![\w.-]) anchors at the token start, so "a.a.a..." without a
# supported extension is scanned once, not once per dot.
_LOCAL_FILE_ACTION_RE = re.compile(
    r"(?<![\w.-])[\w][\w.-]*\.(?:csv|xlsx|xls|ods)\b"
    r"|\b(?:summarize|summarise|total|sum|average|analyze|analyse|check|read|open|count|inspect)"
    r"\b[^.!?]{0,40}\b(?:csv|spreadsheet)\b"
    r"|\b(?:csv|spreadsheet)\b[^.!?]{0,40}\b(?:total|sum|average|column|rows?)\b"
)

# Strong local action: an operation on the file's data, not a mere
# reference to a file or format. A research turn that only references
# one ("Research how Excel handles workbook.xlsx files", "Read a csv
# parsing paper and cite the findings") must not select everyday, or
# resolve_handoff zeroes its research budget. A strong action inside a
# compound request ("total the amount column in sales.csv and email
# it") still selects everyday alongside the other capability.
_STRONG_LOCAL_FILE_ACTION_RE = re.compile(
    r"\b(?:summarize|summarise|total|sum|average|analyze|analyse|count)"
    r"\b[^.!?]{0,40}\b(?:csv|spreadsheet)\b"
    r"|\b(?:csv|spreadsheet)\b[^.!?]{0,40}\b(?:total|sum|average|column|rows?)\b"
    r"|(?<![\w.-])[\w][\w.-]*\.(?:csv|xlsx|xls|ods)\b[^.!?]{0,40}"
    r"\b(?:total|sum|average|column|rows?|email|send|save)\b"
    r"|\b(?:total|sum|average|column)\b[^.!?]{0,40}"
    r"(?<![\w.-])[\w][\w.-]*\.(?:csv|xlsx|xls|ods)\b"
)

_trigger_embed_cache: OrderedDict[tuple, tuple[object | None, np.ndarray]] = OrderedDict()
_trigger_embed_cache_lock = threading.Lock()
_TRIGGER_EMBED_CACHE_MAX = 256

_CAP_VECTOR_CACHE_DIR_DEFAULT = "capability_vectors"


def _embedding_geometry(embedder: Embedder) -> tuple | None:
    """Only the known HTTP embedder has a reproducible cross-process identity."""
    from cognition.memory.vecstore import HarrierEmbedder, _flyal_mode

    if not isinstance(embedder, HarrierEmbedder):
        return None
    return (type(embedder).__module__, type(embedder).__qualname__,
            embedder.base_url, embedder.model, embedder.dims, _flyal_mode())


def _capability_vector_cache_path(cap: Capability, embedder: Embedder) -> Path | None:
    geometry = _embedding_geometry(embedder)
    if geometry is None:
        # A foreign embedder may hide model/preprocessing settings. Persisting
        # by its class name would reuse unrelated vectors after a restart.
        return None
    payload = {
        "version": 2,
        "triggers": list(cap.triggers),
        "cap_id": cap.id,
        "embedder": geometry,
    }
    return reason.cache_vector_path(
        payload,
        cache_dir_env="CAP_VECTOR_CACHE_DIR",
        default_dir=_CAP_VECTOR_CACHE_DIR_DEFAULT,
        per_user=True,
    )


def _validated_trigger_vector(raw, embedder: Embedder) -> np.ndarray:
    vec = np.asarray(raw, dtype=np.float32)
    geometry = _embedding_geometry(embedder)
    if vec.ndim != 1 or not vec.size or not np.isfinite(vec).all():
        raise ValueError("invalid capability embedding")
    if geometry is not None and vec.shape != (embedder.dims,):
        raise ValueError("capability embedding dimension mismatch")
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("invalid capability embedding norm")
    return vec / norm


def _remember_trigger_vector(key: tuple, embedder: Embedder, vec: np.ndarray) -> None:
    with _trigger_embed_cache_lock:
        # Keep foreign instances alive while their entries exist: otherwise
        # Python may recycle an id and make an unrelated instance hit the cache.
        owner = embedder if _embedding_geometry(embedder) is None else None
        _trigger_embed_cache[key] = (owner, vec.copy())
        _trigger_embed_cache.move_to_end(key)
        while len(_trigger_embed_cache) > _TRIGGER_EMBED_CACHE_MAX:
            _trigger_embed_cache.popitem(last=False)


def _get_trigger_embedding(cap: Capability, embedder: Embedder) -> np.ndarray:
    geometry = _embedding_geometry(embedder)
    key = (cap.id, cap.triggers, geometry if geometry is not None else (id(embedder),))
    with _trigger_embed_cache_lock:
        cached = _trigger_embed_cache.get(key)
        if cached is not None:
            _trigger_embed_cache.move_to_end(key)
            return cached[1].copy()

    disk_path = _capability_vector_cache_path(cap, embedder)
    if disk_path is not None and disk_path.exists():
        try:
            with disk_path.open("rb") as f:
                with np.load(f, allow_pickle=False) as data:
                    vec = _validated_trigger_vector(data["vector"], embedder)
            _remember_trigger_vector(key, embedder, vec)
            return vec
        except Exception:
            log.warning("capability: failed to load cached trigger embedding")

    text = " | ".join(cap.triggers)
    vec = _validated_trigger_vector(embedder.embed_query(text), embedder)

    if disk_path is not None:
        temporary = None
        try:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=disk_path.parent, suffix=".npz", delete=False) as f:
                temporary = Path(f.name)
                np.savez(f, vector=vec)
            temporary.replace(disk_path)
        except Exception:
            log.warning("capability: failed to write trigger embedding cache")
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    log.warning("capability: failed to remove temporary embedding cache")

    _remember_trigger_vector(key, embedder, vec)
    return vec


def match_capabilities(
    user_input: str, embedder: Embedder | None = None, threshold: float = _CAPABILITY_THRESHOLD,
    query_vector: np.ndarray | None = None,
) -> list[str]:
    """Return matched capability ids for this turn. Falls back to substring
    match against trigger phrases if no embedder is available or embedding
    fails — never raises.

    query_vector — pre-computed _CAPABILITY_INSTRUCT embedding; skips the
    redundant embedding HTTP call when provided.
    """
    folded = user_input.casefold()
    # Preserve clear action requests even if the embedding only matched
    # another part of a compound request (e.g. "translate ... and email").
    explicit = [cid for cid, terms in _CAPABILITY_KEYWORDS.items()
                if cid in CAPABILITIES and _capability_text_matches(folded, terms)]
    if "everyday" in CAPABILITIES and "everyday" not in explicit \
            and _LOCAL_FILE_ACTION_RE.search(folded) \
            and ("research" not in explicit
                 or _STRONG_LOCAL_FILE_ACTION_RE.search(folded)):
        explicit.append("everyday")
    if embedder is not None:
        try:
            if query_vector is not None:
                query_vec = reason.normalize_vec(np.asarray(query_vector, dtype=np.float32))
            else:
                query_vec = np.asarray(embedder.embed_query(user_input, instruct=_CAPABILITY_INSTRUCT), dtype=np.float32)
                query_vec = reason.normalize_vec(query_vec)
            matched = []
            for cap in CAPABILITIES.values():
                trig_vec = _get_trigger_embedding(cap, embedder)
                score = float(np.dot(query_vec, trig_vec))
                if score >= threshold:
                    matched.append(cap.id)
            if matched:
                return list(dict.fromkeys(matched + explicit))
        except Exception:
            log.warning("capability: embedding matching failed, falling back to phrase matching")
    phrases = [cap.id for cap in CAPABILITIES.values() if _capability_text_matches(folded, cap.triggers)]
    return list(dict.fromkeys(phrases + explicit))


def filtered_tool_schemas(all_schemas: list[dict], cap_ids: list[str]) -> list[dict]:
    """Narrow the full tool schema list to always-on tools plus whatever
    domains the matched capabilities pull in. No match -> return everything
    unchanged, so this can only reduce tool-list size, never regress a turn
    that the old keyword/semantic matching would have handled fine.

    This is the ONLY domain filter pass — callers should not apply a second,
    separate domain filter on top of this one (see resolve_handoff's
    tool_domains, which is derived from the same CAPABILITIES table and is
    provided for callers that need the resolved domain set without
    re-deriving it, not for a second filtering pass).
    """
    if not cap_ids:
        return all_schemas
    # Filter out unknown capability IDs to avoid KeyError
    valid_cap_ids = [cid for cid in cap_ids if cid in CAPABILITIES]
    domains = {d for cid in valid_cap_ids for d in CAPABILITIES[cid].tool_domains}

    effective_domains = registry.get_tool_domains()
    effective_always_on = registry.get_always_on_tools()

    keep = set(effective_always_on)
    for schema in all_schemas:
        name = schema["function"]["name"]
        if effective_domains.get(name) in domains:
            keep.add(name)
    filtered = [s for s in all_schemas if s["function"]["name"] in keep]
    return filtered or all_schemas
