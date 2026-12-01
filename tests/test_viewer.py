"""Specifications for reading artifacts while their writers are active."""

import json

from terminal_agents_rl.viewer.data import Run, Tail, discover, records, transcript


def describe_live_reader():
    def it_waits_for_a_complete_line_and_reads_appends_once(tmp_path):
        path = tmp_path / "events"
        path.write_text('{"step":')
        tail = Tail()
        assert tail.read(path) == []
        with path.open("a") as stream:
            stream.write("1}\n")
        assert list(records(tail.read(path))) == [{"step": 1}]
        assert tail.read(path) == []

    def it_recovers_from_truncation(tmp_path):
        path = tmp_path / "events"
        path.write_text("long first entry\n")
        tail = Tail()
        tail.read(path)
        path.write_text("new\n")
        assert tail.read(path) == ["new"]

    def it_discovers_outputs_and_keeps_batch_membership_unknown(tmp_path):
        output = tmp_path / "runs/r0001/output/r0001"
        monitor = output / "monitors/file/traces"
        monitor.mkdir(parents=True)
        row = {"id": "a", "group": "g", "trace_ids": ["t"], "reward": 0}
        (monitor / "stream.index.jsonl").write_text(json.dumps(row) + "\n")
        logs = output / "logs/attempt_1"
        logs.mkdir(parents=True)
        (logs / "orchestrator.log").write_text(
            "Train batch 16/32 (50%) (+4 buffered); 48 inflight episodes\n"
        )
        run = Run(output)
        run.refresh()
        assert discover(tmp_path) == [output]
        assert "50%" in run.progress and "48 active" in run.progress
        assert run.membership(row) == "Unknown / not yet shipped"
        annotation = monitor / "annotations"
        annotation.mkdir()
        (annotation / "orchestrator.index.jsonl").write_text(
            json.dumps({"trace_id": "t", "info": {"ship": {"step": 2}}}) + "\n"
        )
        run.refresh()
        assert run.membership(row) == "2"
        assert len(run.rows) == 1

    def it_preserves_recorded_reasoning_and_tool_calls():
        record = {
            "traces": [
                {
                    "nodes": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Check the file",
                                "tool_calls": [{"name": "bash"}],
                            }
                        }
                    ]
                }
            ]
        }
        text = transcript(record)
        assert "Check the file" in text and "bash" in text


def describe_terminal_viewer():
    def it_opens_a_transcript_and_preserves_selection_on_refresh(tmp_path):
        import asyncio

        import pytest

        pytest.importorskip("textual")
        pytest.importorskip("pyzstd")
        from textual.widgets import DataTable, RichLog

        from terminal_agents_rl.viewer.app import TrainingViewer

        output = tmp_path / "output"
        monitor = output / "monitors/file/traces"
        (monitor / "stream").mkdir(parents=True)
        record = {
            "task": {"data": {"name": "sample"}},
            "traces": [
                {"nodes": [{"message": {"role": "assistant", "content": "Recorded thought"}}]}
            ],
        }
        record["traces"][0]["info"] = {"arrival": {"step": 2}}
        (monitor.parent / "metrics.jsonl").write_text(
            json.dumps({"step": 2, "train/agg/all/agent/reward/mean": 0.0}) + "\n"
        )
        (monitor / "stream/00000.jsonl").write_text(json.dumps(record) + "\n")
        (monitor / "stream.index.jsonl").write_text(
            json.dumps({"id": "episode", "group": "group", "chunk": 0, "offset": 0, "reward": 0})
            + "\n"
        )

        async def exercise():
            app = TrainingViewer(tmp_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                assert app.query_one("#episodes", DataTable).row_count == 1
                await pilot.press("f4")
                await pilot.pause()
                assert app.focused.id == "metrics"
                await pilot.press("f2")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert app.focused.id == "episodes"
                await pilot.press("enter")
                await pilot.pause()
                assert app.query_one("#transcript", RichLog).lines
                await pilot.press("f4")
                await pilot.pause()
                app.query_one("#reward-history", DataTable).focus()
                await pilot.press("enter")
                await pilot.pause()
                assert app.step_filter == 2
                assert app.focused.id == "episodes"
                reward = app.query_one("#episodes", DataTable).get_row_at(0)[2]
                assert str(reward) == "0" and reward.style == "bold red"
                await pilot.press("enter")
                await pilot.pause()
                assert app.query_one("#transcript", RichLog).lines
                app.poll()
                assert app.query_one("#episodes", DataTable).row_count == 1
                app.action_follow()
                assert not app.following
                await pilot.press("q")
                await pilot.pause()
                assert not app.is_running

        asyncio.run(exercise())


def describe_health_history():
    def it_keeps_reward_history_separate_from_other_producers():
        from terminal_agents_rl.viewer.health import REWARD, Health

        health = Health()
        health.add({"step": 1, "time": 10, REWARD: 0.25})
        health.add({"step": 1, "time": 11, "loss/mean": -0.1})
        health.add({"step": None, "time": 12, "unrelated": 3})
        health.add({"step": 2, "time": 13, REWARD: 0.5})
        assert health.reward_points() == [(1, 0.25), (2, 0.5)]
        assert health.latest[REWARD] == (0.5, 2, 13)
        health.add({"step": 3, REWARD: float("nan")})
        assert len(health.reward_points()) == 2


def describe_readable_transcript():
    def it_renders_commands_without_json_escaping():
        from terminal_agents_rl.viewer.transcript import transcript

        record = {
            "traces": [
                {
                    "nodes": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Inspect files",
                                "tool_calls": [
                                    {"name": "bash", "arguments": '{"command": "ls\\npwd"}'}
                                ],
                            }
                        },
                        {"message": {"role": "tool", "content": "file.txt"}},
                    ]
                }
            ]
        }
        text = transcript(record)
        assert "TURN 1 · AGENT" in text
        assert "REASONING" in text
        assert "ls\npwd" in text
        assert "TOOL OUTPUT" in text
        assert '"tool_calls"' not in text

    def it_uses_distinct_panels_and_omits_absent_reasoning():
        from rich.panel import Panel

        from terminal_agents_rl.viewer.transcript import transcript_blocks

        record = {
            "task": {"data": {"name": "task", "prompt": "Fix it"}},
            "traces": [
                {
                    "rewards": {"reward": 0},
                    "nodes": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {"name": "bash", "arguments": '{"command": "pytest"}'}
                                ],
                            }
                        },
                        {"message": {"role": "tool", "content": "1 failed"}},
                    ],
                }
            ],
        }
        blocks = transcript_blocks(record)
        assert all(isinstance(block, Panel) for block in blocks)
        titles = [str(block.title) for block in blocks]
        assert any("Command" in title for title in titles)
        assert any("Environment output" in title for title in titles)
        assert not any("Reasoning" in title for title in titles)
