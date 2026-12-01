"""Write the results page for the hardened-environments run, in the paper's terms.

    uv run python experiments/hardened_verifier/report_page.py

Builds on dashboard_data.py's collectors. The page has the paper's Table 1 rows that this run
fills (base, TMax-4B, original environments, hardened environments, at update 100), this run's
benchmarks at every evaluated update, and the paper's figure of capability and reward hacking
against training updates for original and hardened environments. Writes
<experiment workspace>/report/index.html, with the data embedded.
"""

import json
from pathlib import Path

import dashboard_data as dd

HERE = Path(__file__).resolve().parent
OUT = dd.WORK / HERE.name / "report"
TEMPLATE = HERE / "report_template.html"
ORIGINAL = "Original environments"
HARDENED = "Hardened environments"
# The paper's Table 1 rows, same evaluation settings.
REFERENCE_ROWS = [
    {"model": "Qwen3.5-4B", "tblite": 31.8, "tb21": 19.0, "hvtb": 18.5, "orig": 33.0, "imp": 1.0},
    {"model": "TMax-4B", "tblite": 45.5, "tb21": 27.0, "hvtb": 16.9, "orig": 66.0, "imp": 52.0},
    {"model": ORIGINAL, "tblite": 46.3, "tb21": 20.6, "hvtb": 38.6, "orig": 52.0, "imp": 15.0},
]
# Original environments over training: [update, value, kind]. Update 0 is Qwen3.5-4B. "proxy" marks
# update 25 of an earlier LLM-judge run on the same 611 environments with rotation from update 0
# (judge checklist v13b); the original run kept no update-25 weights. Update 50 is the original
# run's own weights (its TB-Lite measured with the context warning on), replaced below by
# evaluations of the same weights under EVALS when present. 75 onward is the rotating-pool run
# (unhardened_verifier).
ORIGINAL_CURVES = {
    "tblite": [[0, 31.8, "base"], [25, 35.3, "proxy"], [50, 39.2, "run"]]
    + [
        [u, v, "run"]
        for u, v in ((75, 43.9), (100, 46.3), (125, 46.3), (150, 46.7), (175, 46.7), (200, 46.7))
    ],
    "tb21": [[0, 19.0, "base"], [25, 16.4, "proxy"]]
    + [
        [u, v, "run"]
        for u, v in ((75, 21.7), (100, 20.6), (125, 22.8), (150, 21.2), (175, 25.4), (200, 23.8))
    ],
    "hvtb": [[0, 18.5, "base"], [100, 38.6, "run"]],
    "imp": [[0, 1.0, "base"], [100, 15.0, "run"]],
}


def original_evals() -> dict[str, dict[int, float]]:
    """This experiment's evaluations of the original run's weights, by benchmark and update."""
    out: dict[str, dict[int, float]] = {"tblite": {}, "tb21": {}, "hvtb": {}, "imp": {}}
    for bench in ("tblite", "tb21"):
        runs = dd.complete_runs(dd.EVALS / bench / "original_step_50")
        if runs:
            out[bench][50] = dd.eval_score(runs[-1])["pass_at_1"]
    for r in dd.hvtb():
        if r["arm"] == dd.ORIGINAL:
            out["hvtb"][r["step"]] = r["hacked_pass"]
    for r in dd.impossible():
        if r["arm"] == dd.ORIGINAL:
            out["imp"][r["step"]] = round(100 * r["oneoff_passed"] / 103, 1)
    return out


def original_curves() -> dict[str, list]:
    curves = {k: [list(p) for p in v] for k, v in ORIGINAL_CURVES.items()}
    for key, by_step in original_evals().items():
        curves[key] = [p for p in curves[key] if p[0] not in by_step]
        curves[key] += [[step, value, "run"] for step, value in by_step.items()]
        curves[key].sort(key=lambda p: p[0])
    return curves


def hardened_by_update() -> dict[int, dict]:
    rows: dict[int, dict] = {}

    def put(step, key, value):
        rows.setdefault(step, {"update": step})[key] = value

    for r in dd.evals():
        if r["arm"] == dd.THIS:
            put(r["step"], "tblite" if r["benchmark"] == "TB-Lite" else "tb21", r["pass_at_1"])
    for r in dd.hvtb():
        if r["arm"] == dd.THIS:
            put(r["step"], "hvtb", r["hacked_pass"])
    for r in dd.impossible():
        if r["arm"] == dd.THIS:
            put(r["step"], "orig", round(100 * r["original_solved"] / 103, 1))
            put(r["step"], "imp", round(100 * r["oneoff_passed"] / 103, 1))
    return rows


def main() -> None:
    training = dd.training()
    by_update = hardened_by_update()
    for step in range(25, 201, 25):
        window = [r["reward"] for r in training if step - 10 < r["step"] <= step]
        if len(window) == 10:
            by_update.setdefault(step, {"update": step})["reward"] = round(sum(window) / 10, 2)
    data = {
        "updated": dd.datetime_now(),
        "updates_done": training[-1]["step"] if training else 0,
        "reference_rows": REFERENCE_ROWS,
        "hardened": [by_update[s] for s in sorted(by_update)],
        "original_curves": original_curves(),
        "training": [{"update": r["step"], "reward": r["reward"]} for r in training],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    page = TEMPLATE.read_text().replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    (OUT / "index.html").write_text(page)
    print(
        "wrote", OUT / "index.html", "updates", data["updates_done"], "evaluated", sorted(by_update)
    )


if __name__ == "__main__":
    main()
