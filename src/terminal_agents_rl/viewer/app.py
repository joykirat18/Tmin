"""Keyboard-driven, read-only terminal view of training artifacts."""

import argparse
from pathlib import Path

from rich.panel import Panel
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    Input,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from terminal_agents_rl.viewer.data import Run, discover, episode


class TrainingViewer(App):
    CSS = """
    #runs {height: 6;}
    #status {height: 5;}
    #search {height: 3;}
    DataTable {height: 1fr;}
    TextArea, RichLog {height: 1fr;}
    #reward-title {height: 3;}
    #reward-history {height: 10;}
    #health-note {height: 3;}
    """
    BINDINGS = [
        Binding("q", "quit_shortcut", "Quit", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True, show=False),
        Binding("ctrl+p", "follow", "Pause updates", priority=True),
        Binding("f1", "runs", "Runs", priority=True),
        Binding("f2", "view('groups')", "Groups", priority=True),
        Binding("f3", "view('episodes')", "Trajectories", priority=True),
        Binding("f4", "view('metrics')", "Health", priority=True),
        Binding("f5", "view('logs')", "Logs", priority=True),
    ]

    def __init__(self, path):
        super().__init__()
        self.outputs = discover(path)
        self.run_data = None
        self.following = True
        self.group_filter = None
        self.step_filter = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield DataTable(id="runs", cursor_type="row")
        yield Static(
            "Select a run. No runs found means no prime-rl file-monitor artifacts.", id="status"
        )
        yield Input(placeholder="Filter episode ID or group ID", id="search")
        with TabbedContent(id="views"):
            with TabPane("Groups", id="groups-tab"):
                yield DataTable(id="groups", cursor_type="row")
            with TabPane("Trajectories", id="episodes-tab"):
                yield DataTable(id="episodes", cursor_type="row")
            with TabPane("Transcript", id="transcript-tab"):
                yield RichLog(id="transcript", wrap=True, highlight=True, markup=False)
            with TabPane("Configuration", id="config-tab"):
                yield TextArea(read_only=True, id="config")
            with TabPane("Health", id="metrics-tab"):
                yield Static(
                    "Mean reward over training steps · waiting for measurements", id="reward-title"
                )
                yield DataTable(id="reward-history", cursor_type="row")
                yield Static(
                    "All-returned reward and filtered training-cohort reward are different populations.\nThese are training metrics, not held-out evaluation scores.",
                    id="health-note",
                )
                yield DataTable(id="metrics", cursor_type="row")
            with TabPane("Logs", id="logs-tab"):
                yield TextArea(read_only=True, id="logs")
        yield Footer()

    def on_mount(self):
        table = self.query_one("#runs", DataTable)
        table.add_columns("Run", "Output directory")
        for index, output in enumerate(self.outputs):
            table.add_row(output.name, str(output), key=str(index))
        self.query_one("#groups", DataTable).add_columns(
            "Group", "Task", "Received", "Pass", "Fail", "Error"
        )
        self.query_one("#episodes", DataTable).add_columns(
            "Episode", "Group", "Reward", "Turns", "Seconds", "Batch step"
        )
        self.query_one("#reward-history", DataTable).add_columns(
            "Training step", "Mean reward · all returned"
        )
        self.query_one("#metrics", DataTable).add_columns("Metric", "Latest", "Step", "Recorded")
        self.set_interval(2, self.poll)
        if self.outputs:
            self.run_data = Run(self.outputs[0])
            self.poll()

    def check_action(self, action, parameters):
        if action == "quit_shortcut" and isinstance(self.focused, Input):
            return False
        return True

    def action_quit_shortcut(self):
        self.exit()

    def action_runs(self):
        self.query_one("#runs", DataTable).focus()

    def action_view(self, name):
        self.query_one("#views", TabbedContent).active = name + "-tab"
        self.call_after_refresh(self.query_one("#" + name).focus)

    def update_health(self):
        self.fill("metrics", self.run_data.health.rows())
        points = self.run_data.health.reward_points()
        self.fill("reward-history", [(str(step), [step, f"{value:.4f}"]) for step, value in points])
        if points:
            start, end = points[0][0], points[-1][0]
            label = f"Mean reward · all returned | steps {start}–{end} | latest {points[-1][1]:.3f}"
            label += "\nOne row per recorded step; missing steps are not treated as zero."
        else:
            label = "Mean reward · no completed-step measurements yet"
        self.query_one("#reward-title", Static).update(label)

    def action_follow(self):
        self.following = not self.following
        self.sub_title = "Following" if self.following else "Updates paused"

    def poll(self):
        if not self.following or self.run_data is None:
            return
        self.run_data.refresh()
        self.query_one("#status", Static).update(
            self.run_data.progress + "\n" + self.run_data.freshness()
        )
        self.populate()
        configs = sorted(
            (self.run_data.output / "configs").glob("attempt_*/resolved/orchestrator.json")
        )
        if configs:
            self.update_text("config", str(configs[-1]) + "\n" + configs[-1].read_text())
        self.update_health()
        logs = "\n\n".join(
            str(p) + "\n" + "\n".join(lines) for p, lines in self.run_data.logs.items()
        )
        self.update_text("logs", logs)

    def update_text(self, name, content):
        area = self.query_one("#" + name, TextArea)
        if area.text != content:
            position = area.scroll_offset
            area.load_text(content)
            area.scroll_to(x=position.x, y=position.y, animate=False)

    def populate(self):
        groups = []
        for group, rows in self.run_data.groups().items():
            groups.append(
                (
                    group,
                    [
                        group,
                        self.run_data.task_name(rows[0]),
                        len(rows),
                        Text(str(sum(r.get("reward") == 1 for r in rows)), style="green"),
                        Text(str(sum(r.get("reward") == 0 for r in rows)), style="red"),
                        sum(not r.get("ok", False) for r in rows),
                    ],
                )
            )
        self.fill("groups", groups)
        self.populate_episodes()

    def filtered_episodes(self):
        query = self.query_one("#search", Input).value.lower()
        rows = [
            r
            for r in self.run_data.rows.values()
            if query in (r["id"] + str(r.get("group"))).lower()
        ]
        if self.group_filter:
            rows = [r for r in rows if r.get("group") == self.group_filter]
        if self.step_filter is not None:
            rows = [r for r in rows if self.run_data.arrival_step(r) == self.step_filter]
        return rows

    def populate_episodes(self):
        rows = self.filtered_episodes()
        values = [
            (
                r["id"],
                [
                    r["id"],
                    r.get("group"),
                    reward_cell(r.get("reward")),
                    r.get("turns"),
                    round(r.get("duration") or 0, 1),
                    self.run_data.membership(r),
                ],
            )
            for r in rows
        ]
        self.fill("episodes", values)

    def fill(self, name, rows):
        table = self.query_one("#" + name, DataTable)
        selected = (
            table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
            if table.row_count
            else None
        )
        table.clear()
        for key, cells in rows:
            table.add_row(*(c if isinstance(c, Text) else str(c) for c in cells), key=key)
        if selected in table.rows:
            table.move_cursor(row=table.get_row_index(selected))

    def on_input_changed(self):
        if self.run_data:
            self.group_filter = None
            self.step_filter = None
            self.sub_title = "All episodes"
            self.populate()

    def on_data_table_row_selected(self, event):
        key = event.row_key.value
        if event.data_table.id == "runs":
            self.run_data = Run(self.outputs[int(key)])
            self.group_filter = None
            self.step_filter = None
            self.poll()
        elif event.data_table.id == "groups":
            self.step_filter = None
            self.group_filter = key
            self.populate()
            self.action_view("episodes")
        elif event.data_table.id == "reward-history":
            self.group_filter = None
            self.step_filter = int(key)
            self.query_one("#search", Input).value = ""
            self.call_after_refresh(self.open_step, int(key))
        elif event.data_table.id == "episodes":
            self.open_episode(key)

    def open_step(self, step):
        self.step_filter = step
        self.sub_title = (
            f"Arrived during step {step} · includes unshipped episodes; edit filter to clear"
        )
        self.populate_episodes()
        self.action_view("episodes")

    def open_episode(self, key):
        try:
            record = episode(self.run_data.output, self.run_data.rows[key])
            from terminal_agents_rl.viewer.transcript import transcript_blocks

            blocks = transcript_blocks(record)
        except (OSError, ValueError) as error:
            blocks = [Panel(f"Unable to read episode: {error}", border_style="red")]
        log = self.query_one("#transcript", RichLog)
        log.clear()
        for block in blocks:
            log.write(block)
        self.action_view("transcript")


def reward_cell(value):
    if value is None:
        return Text("Unknown", style="dim")
    color = "bold red" if value == 0 else ("green" if value == 1 else "yellow")
    return Text(str(value), style=color)


def main():
    parser = argparse.ArgumentParser(description="Read-only prime-rl training viewer")
    parser.add_argument("directory", type=Path)
    TrainingViewer(parser.parse_args().directory).run()


if __name__ == "__main__":
    main()
