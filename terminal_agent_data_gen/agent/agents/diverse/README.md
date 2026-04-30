# Diverse Local Agents

This directory contains 100 local function-calling harness variants for generating generic terminal-agent data. Each variant file listed below is selectable with `agent.path` and exports an `AGENT` definition. Support files such as `surfaces.py` and `__init__.py` are not standalone agents.

The suite mixes tool names, argument schemas, compaction styles, and prompting conventions inspired by public OpenAI Codex, opencode, Gemini CLI, Qwen Code, Claude Code, Aider, OpenHands/CodeAct, SWE-agent, mini-SWE-agent, Cline, Roo Code, Continue, and Goose behavior. These are local recorder-compatible harness definitions, not wrappers around those external CLIs.

Use paths like:

```toml
[agent]
path = "terminal_agent_data_gen/agent/agents/diverse/aider_code_shell_edit.py"
```

The Terminus-2 tmux mono-tool harness lives separately in `terminal_agent_data_gen/agent/agents/terminus_2/`.

## Agent Index

| Agent | Tool Names | Compactor |
| --- | --- | --- |
| `aider_architect_execute_patch.py` | `inspect_file, execute_command, patch_file` | `codex` |
| `aider_ask_code_cline_tools.py` | `read_file, write_to_file, replace_in_file, search_files, execute_command, update_todo` | `opencode` |
| `aider_code_shell_edit.py` | `read, shell, edit` | `default` |
| `aider_commit_loop_mini_bash.py` | `bash` | `default` |
| `aider_diff_fenced_swe_aci.py` | `search, open, bash, edit, submit_checklist` | `terminus_2` |
| `aider_file_set_gemini_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, update_plan` | `default` |
| `aider_lint_test_codeact.py` | `execute_bash, inspect_file, task_tracker` | `default` |
| `aider_repo_map_aider_diff.py` | `read, shell, patch_file, replace_in_file, search_code` | `codex` |
| `aider_semantic_replace_read_only.py` | `list_files, search_code, inspect_file` | `opencode` |
| `aider_undo_safe_qwen_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, todo_write` | `opencode` |
| `claude_code_full.py` | `read, bash, edit, write, ls, grep, find, update_plan` | `opencode` |
| `claude_code_slim.py` | `read, bash, edit` | `opencode` |
| `cline_approval_cline_tools.py` | `read_file, write_to_file, replace_in_file, search_files, execute_command, update_todo` | `opencode` |
| `cline_browserless_codeact.py` | `execute_bash, inspect_file, task_tracker` | `default` |
| `cline_checkpoint_aider_diff.py` | `read, shell, patch_file, replace_in_file, search_code` | `codex` |
| `cline_codebase_read_only.py` | `list_files, search_code, inspect_file` | `opencode` |
| `cline_focus_chain_mini_bash.py` | `bash` | `default` |
| `cline_mcp_swe_aci.py` | `search, open, bash, edit, submit_checklist` | `terminus_2` |
| `cline_new_task_qwen_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, todo_write` | `opencode` |
| `cline_plan_act_execute_patch.py` | `inspect_file, execute_command, patch_file` | `codex` |
| `cline_safe_edit_gemini_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, update_plan` | `default` |
| `cline_terminal_monitor_continue_edit.py` | `view, edit, terminal, codebase_search` | `opencode` |
| `codex_full.py` | `read, bash, apply_patch, edit, write, grep, find, update_plan` | `codex` |
| `codex_plan.py` | `read, bash, apply_patch, update_plan` | `codex` |
| `codex_search_patch.py` | `read, grep, find, apply_patch` | `codex` |
| `codex_slim.py` | `bash, apply_patch` | `codex` |
| `continue_agent_gemini_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, update_plan` | `default` |
| `continue_autocomplete_context_goose_ext.py` | `shell, developer__read_file, developer__edit_file, task_tracker` | `default` |
| `continue_chat_continue_edit.py` | `view, edit, terminal, codebase_search` | `opencode` |
| `continue_codebase_execute_patch.py` | `inspect_file, execute_command, patch_file` | `codex` |
| `continue_edit_qwen_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, todo_write` | `opencode` |
| `continue_ide_refactor_shell_edit.py` | `read, shell, edit` | `default` |
| `continue_index_codeact.py` | `execute_bash, inspect_file, task_tracker` | `default` |
| `continue_local_model_cline_tools.py` | `read_file, write_to_file, replace_in_file, search_files, execute_command, update_todo` | `opencode` |
| `continue_rules_aider_diff.py` | `read, shell, patch_file, replace_in_file, search_code` | `codex` |
| `continue_terminal_full_alias.py` | `inspect_file, command, modify_file, save_file, locate_files, search_code, task_tracker` | `default` |
| `file_ops_only.py` | `read, write, edit, ls, find` | `default` |
| `gemini_full.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, update_plan` | `default` |
| `gemini_plan.py` | `run_shell_command, read_file, list_directory, update_plan` | `default` |
| `gemini_slim.py` | `run_shell_command, read_file, replace` | `default` |
| `gemini_yolo.py` | `run_shell_command, replace, write_file` | `default` |
| `generic_full.py` | `read, bash, edit, write, ls, grep, find, update_plan` | `default` |
| `generic_slim.py` | `read, bash` | `default` |
| `goose_desktop_cli_gemini_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, update_plan` | `default` |
| `goose_extensions_swe_aci.py` | `search, open, bash, edit, submit_checklist` | `terminus_2` |
| `goose_mcp_read_only.py` | `list_files, search_code, inspect_file` | `opencode` |
| `goose_workflow_mini_bash.py` | `bash` | `default` |
| `hybrid_claude_codex.py` | `read, bash, apply_patch, edit, update_plan` | `codex` |
| `hybrid_codex_gemini.py` | `run_shell_command, apply_patch, replace, grep, update_plan` | `codex` |
| `hybrid_qwen_opencode.py` | `run_shell_command, read_file, replace, search_file_content, todo_write` | `opencode` |
| `mini_swe_bash_repl_gemini_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, update_plan` | `default` |
| `mini_swe_batch_eval_continue_edit.py` | `view, edit, terminal, codebase_search` | `opencode` |
| `mini_swe_compact_goose_ext.py` | `shell, developer__read_file, developer__edit_file, task_tracker` | `default` |
| `mini_swe_confirm_mini_bash.py` | `bash` | `default` |
| `mini_swe_human_handoff_read_only.py` | `list_files, search_code, inspect_file` | `opencode` |
| `mini_swe_linear_history_shell_edit.py` | `read, shell, edit` | `default` |
| `mini_swe_local_env_qwen_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, todo_write` | `opencode` |
| `mini_swe_sed_edit_full_alias.py` | `inspect_file, command, modify_file, save_file, locate_files, search_code, task_tracker` | `default` |
| `mini_swe_stateless_codeact.py` | `execute_bash, inspect_file, task_tracker` | `default` |
| `mini_swe_yolo_swe_aci.py` | `search, open, bash, edit, submit_checklist` | `terminus_2` |
| `openai_shell.py` | `shell` | `codex` |
| `opencode_full.py` | `run_shell_command, read, replace, write, ls, grep, find, update_plan` | `opencode` |
| `opencode_permissions.py` | `run_shell_command, read, replace, update_plan` | `opencode` |
| `opencode_slim.py` | `run_shell_command, grep, replace` | `opencode` |
| `openhands_cli_goose_ext.py` | `shell, developer__read_file, developer__edit_file, task_tracker` | `default` |
| `openhands_codeact_continue_edit.py` | `view, edit, terminal, codebase_search` | `opencode` |
| `openhands_debug_cline_tools.py` | `read_file, write_to_file, replace_in_file, search_files, execute_command, update_todo` | `opencode` |
| `openhands_explore_codeact.py` | `execute_bash, inspect_file, task_tracker` | `default` |
| `openhands_file_agent_swe_aci.py` | `search, open, bash, edit, submit_checklist` | `terminus_2` |
| `openhands_hooked_full_alias.py` | `inspect_file, command, modify_file, save_file, locate_files, search_code, task_tracker` | `default` |
| `openhands_migration_aider_diff.py` | `read, shell, patch_file, replace_in_file, search_code` | `codex` |
| `openhands_quality_gate_mini_bash.py` | `bash` | `default` |
| `openhands_review_pr_execute_patch.py` | `inspect_file, execute_command, patch_file` | `codex` |
| `openhands_sandbox_shell_edit.py` | `read, shell, edit` | `default` |
| `qwen_full.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, todo_write` | `opencode` |
| `qwen_skills.py` | `run_shell_command, read_file, search_file_content, todo_write` | `opencode` |
| `qwen_slim.py` | `run_shell_command, replace, write_file` | `opencode` |
| `roo_architect_goose_ext.py` | `shell, developer__read_file, developer__edit_file, task_tracker` | `default` |
| `roo_autonomous_aider_diff.py` | `read, shell, patch_file, replace_in_file, search_code` | `codex` |
| `roo_code_full_alias.py` | `inspect_file, command, modify_file, save_file, locate_files, search_code, task_tracker` | `default` |
| `roo_cost_aware_codeact.py` | `execute_bash, inspect_file, task_tracker` | `default` |
| `roo_custom_mode_swe_aci.py` | `search, open, bash, edit, submit_checklist` | `terminus_2` |
| `roo_debug_shell_edit.py` | `read, shell, edit` | `default` |
| `roo_docs_mini_bash.py` | `bash` | `default` |
| `roo_product_cline_tools.py` | `read_file, write_to_file, replace_in_file, search_files, execute_command, update_todo` | `opencode` |
| `roo_qa_execute_patch.py` | `inspect_file, execute_command, patch_file` | `codex` |
| `roo_security_read_only.py` | `list_files, search_code, inspect_file` | `opencode` |
| `search_edit.py` | `ls, grep, find, read, edit` | `default` |
| `shell_plan.py` | `bash, update_plan` | `default` |
| `swe_agent_aci_read_only.py` | `list_files, search_code, inspect_file` | `opencode` |
| `swe_agent_issue_fix_gemini_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, update_plan` | `default` |
| `swe_agent_line_edit_qwen_alias.py` | `run_shell_command, read_file, write_file, replace, list_directory, search_file_content, glob, todo_write` | `opencode` |
| `swe_agent_minimal_tools_execute_patch.py` | `inspect_file, execute_command, patch_file` | `codex` |
| `swe_agent_python_repo_shell_edit.py` | `read, shell, edit` | `default` |
| `swe_agent_regression_aider_diff.py` | `read, shell, patch_file, replace_in_file, search_code` | `codex` |
| `swe_agent_search_open_edit_cline_tools.py` | `read_file, write_to_file, replace_in_file, search_files, execute_command, update_todo` | `opencode` |
| `swe_agent_submit_patch_full_alias.py` | `inspect_file, command, modify_file, save_file, locate_files, search_code, task_tracker` | `default` |
| `swe_agent_test_loop_goose_ext.py` | `shell, developer__read_file, developer__edit_file, task_tracker` | `default` |
| `swe_agent_viewer_continue_edit.py` | `view, edit, terminal, codebase_search` | `opencode` |
| `todo.py` | `read, bash, edit, write, update_plan` | `default` |
