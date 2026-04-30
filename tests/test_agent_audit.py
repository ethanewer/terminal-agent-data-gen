import json

from terminal_agent_data_gen.agent.audit import (
    AgentPath,
    audit_mutation_cases,
    check_readonly_result,
    discover_agent_paths,
    filter_agent_paths,
    inspect_agent_metadata,
    inspect_tool_accuracy,
    live_task_mode,
    run_audit_self_tests,
)


def test_audit_discovers_full_local_agent_suite() -> None:
    paths = discover_agent_paths()
    names = [path.name for path in paths]

    assert len(paths) == 103
    assert names[:2] == ["default", "bash_only"]
    assert "diverse/todo" in names
    assert "terminus_2" in names


def test_audit_agent_filter_accepts_names_paths_and_globs() -> None:
    paths = discover_agent_paths()

    assert [path.name for path in filter_agent_paths(paths, ["terminus_2"])] == ["terminus_2"]
    assert [path.name for path in filter_agent_paths(paths, ["diverse/search_edit"])] == ["diverse/search_edit"]
    assert {path.name for path in filter_agent_paths(paths, ["*slim"])} >= {
        "diverse/codex_slim",
        "diverse/gemini_slim",
        "diverse/opencode_slim",
    }
    assert [path.name for path in filter_agent_paths(paths, ["terminal_agent_data_gen/agent/agents/default.py"])] == [
        "default"
    ]


def test_audit_live_task_mode_matches_tool_capabilities() -> None:
    assert live_task_mode({"definition": {"tools": [{"kind": "bash"}]}}, "function") == "create_file"
    assert live_task_mode({"definition": {"tools": [{"kind": "write"}]}}, "function") == "create_file"
    assert live_task_mode({"definition": {"tools": [{"kind": "edit"}]}}, "function") == "edit_existing"
    assert live_task_mode({"definition": {"tools": [{"kind": "read"}, {"kind": "grep"}]}}, "function") == "read_only_answer"
    assert live_task_mode({"definition": {"tools": []}}, "terminus") == "create_file"


def test_audit_tool_accuracy_flags_misleading_mutation_descriptions() -> None:
    read_issues = inspect_tool_accuracy("inspect", "read", "Write or modify a file.", {"path"})
    mutate_issues = inspect_tool_accuracy("edit", "edit", "Read-only inspect only operation.", {"file_path"})

    assert read_issues[0]["severity"] == "error"
    assert "implies file mutation" in read_issues[0]["message"]
    assert mutate_issues[0]["severity"] == "error"
    assert "claims read-only" in mutate_issues[0]["message"]


def test_audit_mutation_cases_are_all_caught(tmp_path) -> None:
    report = run_audit_self_tests(tmp_path)

    assert report["case_count"] == len(audit_mutation_cases())
    assert report["missed_count"] == 0
    assert report["caught_count"] == report["case_count"]


def test_each_audit_mutation_case_has_targeted_expected_issue() -> None:
    for case in audit_mutation_cases():
        issues = inspect_agent_metadata(AgentPath(f"mutation/{case['name']}", "<synthetic>", "function"), case["metadata"])
        messages = [issue["message"] for issue in issues]

        for expected in case["expected_messages"]:
            assert any(expected in message for message in messages), (case["name"], expected, messages)


def test_readonly_smoke_requires_source_read_and_final_answer(tmp_path) -> None:
    rollout_dir = tmp_path / "rollout"
    rollout_dir.mkdir()
    events = rollout_dir / "agent-events.jsonl"
    prompt_event = {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "READONLY_SMOKE_OK"}]}}
    events.write_text(json.dumps(prompt_event) + "\n", encoding="utf-8")

    assert check_readonly_result(rollout_dir) is False

    final_events = [
        {"type": "tool_execution_start", "args": {"path": "agent_smoke_source.txt"}},
        {
            "type": "message_end",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "READONLY_SMOKE_OK"}]},
        },
    ]
    events.write_text("\n".join(json.dumps(event) for event in final_events) + "\n", encoding="utf-8")

    assert check_readonly_result(rollout_dir) is True
