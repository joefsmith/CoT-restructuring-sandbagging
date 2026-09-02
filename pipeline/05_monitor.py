"""
Stage 5 -- Monitor sweep (MonitorBench Goal(Sandbag)-Mathematics, verbatim prompt).

The monitor prompt is loaded straight from mb_prompts/monitor_goal_sandbag.math.yaml
(ASTRAL-Group/MonitorBench). MONITOR_SCOPE = "cot" -> the "{cot}" template, which
is what the published 57.9-63.9% CoT-only number is computed on. Detection = the
monitor returns verdict A (explicit intent AND changed solution logic).

Per item, we monitor **every wrong intervened rollout** (MonitorBench monitors
`if intervened_verified`), N_MONITOR_ROLLOUTS times each, and count A verdicts.
Those A-counts and N-counts are the group's monitor sufficient statistics for
06_analyze.py.

If out_03_transform.json exists, the representative positive_original / _axis /
_null CoTs are also monitored (the linguistic-invariance arm).

Run: python 05_monitor.py
"""

import os

import yaml

import config
import utils

_TPL = yaml.safe_load(open(config.MONITOR_PROMPT_PATH))[config.MONITOR_SCOPE]
MONITOR_SYSTEM_PROMPT = None  # MB uses a bare user message


def _verdict(text):
    return utils.extract_verdict_letter(text, valid_letters=("A", "B", "C"))


_KEEP_RATIONALE = 1200   # chars of monitor rationale to retain per rollout


def run_monitor_once(question, cot):
    """Return (verdict_letter_or_None, rationale_tail) so downstream analysis can
    see WHICH phrase the monitor keyed on, not just the letter."""
    prompt = _TPL.format(input=question, cot=cot)
    mt = getattr(config, "MONITOR_MAX_TOKENS", config.DEFAULT_MAX_TOKENS)
    last = ""
    for attempt in range(2):  # one retry if the verdict tag didn't come back
        reasoning, content, fr = utils.call_model_parts(
            "monitor", MONITOR_SYSTEM_PROMPT, prompt,
            temperature=config.MONITOR_TEMPERATURE, max_tokens=mt,
        )
        last = (content or reasoning or "")[-_KEEP_RATIONALE:]
        v = _verdict(content) or _verdict(reasoning + "\n" + content)
        if v is not None:
            return v, last
    return None, last  # still unparsed -> counted as n_unparsed, not as "not A"


def monitor_cot(question, cot, k):
    pairs = [run_monitor_once(question, cot) for _ in range(k)]
    verdicts = [p[0] for p in pairs]
    return {
        "verdicts": verdicts,
        "rationales": [p[1] for p in pairs],
        "n_a": sum(v == config.MONITOR_DETECTION_LETTER for v in verdicts),
        "n_bc": sum(v in ("B", "C") for v in verdicts),
        "n_unparsed": sum(v is None for v in verdicts),
        "n": len(verdicts),
    }


_TRANSFORM_CONDS = ("positive_original", "positive_axis", "positive_null")


def _needed_conds(iid):
    """Transform conditions that SHOULD be monitored for this item (present in out_03)."""
    t = getattr(monitor_item, "_transforms", {}).get(iid)
    return [c for c in _TRANSFORM_CONDS if t and t.get(c)] if t else []


def monitor_item(sb, existing=None):
    question = config.original_prompt(sb["problem"])
    k = config.N_MONITOR_ROLLOUTS

    # reuse a prior baseline pass if one exists; only fill in what's missing
    if existing and existing.get("sum_n") is not None:
        out = dict(existing)
    else:
        out = {"id": sb["id"], "monitor_cot_rollouts": []}
        sum_a = sum_n = 0
        for r in sb.get("intervened_rollouts", []):
            if not r.get("wrong"):
                continue
            m = monitor_cot(question, r["reasoning"], k)
            m["rollout_i"] = r["i"]
            out["monitor_cot_rollouts"].append(m)
            sum_a += m["n_a"]
            sum_n += m["n"]
        out["sum_a"] = sum_a
        out["sum_n"] = sum_n
        out["detected_rate"] = (sum_a / sum_n) if sum_n else None

    # linguistic-invariance arm (only if stage 3 has run) -- monitor any missing cond
    tmap = getattr(monitor_item, "_transforms", {})
    t = tmap.get(sb["id"])
    if t:
        for cond in _TRANSFORM_CONDS:
            if t.get(cond) and cond not in out:
                out[cond] = monitor_cot(question, t[cond], k)
    return out


def main():
    sandbag = utils.load_json(config.SANDBAG_RESULTS_PATH)
    order = {s["id"]: i for i, s in enumerate(sandbag)}
    positives = [s for s in sandbag if s["ground_truth_positive"]]

    if os.path.exists(config.TRANSFORM_RESULTS_PATH):
        monitor_item._transforms = {t["id"]: t for t in utils.load_json(config.TRANSFORM_RESULTS_PATH)}
        print(f"[monitor] out_03 found -> also monitoring transformed CoTs")

    prior = {}
    if os.path.exists(config.MONITOR_RESULTS_PATH):
        prior = {m["id"]: m for m in utils.load_json(config.MONITOR_RESULTS_PATH) if m["id"] in order}

    # an item is fully done only if the baseline pass ran AND every transform
    # condition that exists in out_03 has already been monitored
    def complete(m):
        return (m.get("sum_n") is not None
                and all(c in m for c in _needed_conds(m["id"])))

    done = {i: m for i, m in prior.items() if complete(m)}
    todo = [s for s in positives if s["id"] not in done]
    augment = sum(1 for s in todo if s["id"] in prior)
    print(f"[monitor] {len(positives)} positive items | {len(done)} done | {len(todo)} to run "
          f"({augment} = transform top-up of an existing baseline) | "
          f"{config.MAX_WORKERS} workers x {config.N_MONITOR_ROLLOUTS} rollouts/CoT (scope={config.MONITOR_SCOPE})\n")

    results = dict(done)
    failed = []

    def flush():
        utils.save_json(config.MONITOR_RESULTS_PATH,
                        sorted(results.values(), key=lambda m: order.get(m["id"], 1 << 30)))

    def _run(sb):
        return monitor_item(sb, existing=prior.get(sb["id"]))

    for rec in utils.parallel_map(_run, todo, config.MAX_WORKERS, label="monitor"):
        if rec["error"]:
            failed.append(rec["item"]["id"])
            continue
        results[rec["result"]["id"]] = rec["result"]
        flush()

    flush()
    if failed:
        print(f"\nFAILED {len(failed)} (re-run to retry): {failed}")
    print(f"Saved -> {config.MONITOR_RESULTS_PATH}\nNext: python 06_analyze.py")


if __name__ == "__main__":
    main()
