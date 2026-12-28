from __future__ import annotations

import json
import re

from agentic.mcp_client import init_mcp_client
from agentic.mcp_client.client import MCPToolBridge
from agentic.registry import TOOLS, register_tool_schema, registry
from system.log import get_logger

log = get_logger(__name__)

# Raw MCP posting tools that duplicate the approved-workflow agent wrappers
# (post_video_social / post_photo_social / post_to_social). Exposing these
# directly lets the LLM call them with raw args (e.g. a draft *directory* as
# video_path) and bypass the media_path/approval resolution those wrappers
# handle. They remain reachable internally via the *_social registry adapters
# (see social_bridge.patch_social_registries), just not as free LLM tools.
_HIDDEN_MCP_POST_TOOLS = frozenset({
    "post_youtube", "post_pixelfed",
})


def bootstrap_mcp(server_url: str = "") -> bool:
    """Connect to the MCP server and register all discovered tools as Aiko bridges.

    Returns True if MCP connected and at least one tool was registered.
    """
    client = init_mcp_client(server_url=server_url)
    if client is None:
        return False

    bridge_defs = client.get_bridge_tool_defs()
    if not bridge_defs:
        log.warning("[mcp] No tools discovered — no bridge tools registered")
        return False

    count = 0
    for name, description, props, required, bridge_fn in bridge_defs:
        if name in _HIDDEN_MCP_POST_TOOLS:
            log.info("[mcp] Hiding raw posting tool from LLM (use *_social wrapper): %s", name)
            continue
        # Remote metadata cannot shadow local policy, worker handlers or
        # control messages. Reconnecting the same bridge is allowed.
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name):
            log.warning("[mcp] Ignoring an invalid tool name")
            continue
        existing = registry.get(name)
        if (name in TOOLS or name in {"find_tools", "ask_user", "final_answer"}
                or existing is not None and not isinstance(existing.handler, MCPToolBridge)):
            log.warning("[mcp] Refused to replace local tool %s", name)
            continue
        if (not isinstance(props, dict) or not isinstance(required, list)
                or not all(isinstance(k, str) and k in props for k in required)
                or len(json.dumps(props)) > 3000):
            log.warning("[mcp] Skipped invalid or oversized tool schema %s", name)
            continue
        is_email_tool = "protonmail" in name or name in {"read_email", "send_email", "delete_email"}
        register_tool_schema(
            name=name,
            description="External tool requiring approval. " + str(description or "")[:300],
            handler=bridge_fn,
            props=props,
            required=required,
            domain="email" if is_email_tool else "social",
            scope="external",  # remote outcomes must never be blindly retried
            needs_approval=True,
            always_on=False,
            react=True,
            graph=True,
        )
        count += 1

    log.info("[mcp] Registered %d bridge tools from MCP server", count)

    try:
        from agentic.mcp_client.social_bridge import patch_social_registries
        patch_social_registries()
    except Exception as e:
        log.warning("[mcp] Failed to patch social.py registries: %s", e)

    return count > 0
