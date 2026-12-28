# Aiko skills

Declarative tool recipes. Each `skills/<name>/skill.yaml` registers a tool
named `skill_<name>` (plus `skills_list` to browse them) — no Python needed.

```yaml
name: my_skill
description: What it does (shown to the model).
when_to_use: When to pick it (shown to the model).
inputs:                       # becomes the tool schema
  topic: {type: string, description: ...}
policy:
  approval: false             # true -> interactive approval before running
  timeout_s: 45               # soft per-step timeout
steps:                        # 1..8 real registered tools, run in order
  - tool: some_tool
    args: {key: $input.topic} # $input.<key> and $last are substituted
```

Notes:
- Steps call real tools through the live registry; a missing tool aborts the
  run with the completed-step count.
- Skill tools reuse the standard approval gate (`needs_approval`), so gated
  skills prompt exactly like other protected tools.
- After adding or editing a manifest, restart Aiko (registration happens at
  import) or run `uv run python util/export_tools_catalog.py` to refresh
  `config/tools.yaml` for the catalog check.

Planned next: `$last.field` JSON-path extraction, conditional steps, and
per-skill network allowlists (see ROADMAP — skills Phase 2).
