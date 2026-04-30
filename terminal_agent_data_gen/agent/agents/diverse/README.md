# Diverse Local Agents

This directory contains local harness variants for generating generic terminal-agent data. Each Python file is selectable with `agent.path` and exports an `AGENT` definition.

The variants intentionally mix tool names, argument schemas, compaction styles, and prompting conventions inspired by public OpenAI Codex, opencode, Gemini CLI, Qwen Code, Claude Code, and Harbor Terminus-2 behavior. They are not wrappers around those external CLIs; they run inside this repository's local recorder-compatible harness.

| Agent | Tool Surface | Compaction |
| --- | --- | --- |
| `codex_full.py` | read, bash, apply_patch, edit, write, grep, find, plan | Codex-style |
| `codex_slim.py` | bash, apply_patch | Codex-style |
| `codex_plan.py` | read, bash, apply_patch, plan | Codex-style |
| `codex_search_patch.py` | read, grep, find, apply_patch | Codex-style |
| `openai_shell.py` | shell | Codex-style |
| `opencode_full.py` | directory shell, read, replace, write, list, grep, find, plan | opencode-style |
| `opencode_slim.py` | directory shell, grep, replace | opencode-style |
| `opencode_permissions.py` | directory shell, read, replace, plan | opencode-style |
| `gemini_full.py` | run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, plan | default |
| `gemini_slim.py` | run_shell_command, read_file, replace | default |
| `gemini_plan.py` | run_shell_command, read_file, list_directory, plan | default |
| `gemini_yolo.py` | run_shell_command, replace, write_file | default |
| `qwen_full.py` | Gemini-derived tools plus `todo_write` | opencode-style |
| `qwen_slim.py` | run_shell_command, replace, write_file | opencode-style |
| `qwen_skills.py` | run_shell_command, read_file, search_file_content, todo_write | opencode-style |
| `claude_code_full.py` | full conservative semantic surface | opencode-style |
| `claude_code_slim.py` | read, bash, edit | opencode-style |
| `hybrid_codex_gemini.py` | run_shell_command, apply_patch, replace, grep, plan | Codex-style |
| `hybrid_qwen_opencode.py` | Qwen/Gemini names with anchored summary | opencode-style |
| `hybrid_claude_codex.py` | conservative planning plus patch edits | Terminus-2-style |
| `generic_full.py` | full generic semantic surface | default |
| `generic_slim.py` | read, bash | default |
| `search_edit.py` | list, grep, find, read, edit | default |
| `file_ops_only.py` | read, write, edit, list, find | default |
| `shell_plan.py` | bash, plan | default |
| `todo.py` | read, bash, edit, write, update_plan | default |

The Terminus-2 tmux mono-tool harness lives in `terminal_agent_data_gen/agent/agents/terminus_2/`.
