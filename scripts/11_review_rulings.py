"""Side-by-side review of extracted rulings (judge-simulation data) and a short quality summary.

Usage (after downloading the Kaggle output into output/qa/):
    python scripts/11_review_rulings.py --rulings output/qa/rulings_pilot_qwen14.jsonl \
        --prompts output/qa/ruling_prompts_pilot.jsonl --out output/qa/rulings_pilot_review.md

For each judgment the review shows the extracted facts, five-part ruling and key holding, the automatic-check
problems, the old rule-based verdict, and (folded) the judgment excerpt Qwen read. Read 20 of them against the
excerpt and note anything wrong in the line under each.
"""

import argparse
import importlib.util
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("runner", os.path.join(ROOT, "notebooks", "paklex_qa_runner.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rulings", default=os.path.join(ROOT, "output", "qa", "rulings_pilot_qwen14.jsonl"))
    ap.add_argument("--prompts", default=os.path.join(ROOT, "output", "qa", "ruling_prompts_pilot.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "qa", "rulings_pilot_review.md"))
    a = ap.parse_args()

    prompts = {p["prompt_id"]: p for p in R.read_jsonl(a.prompts)}
    rows = [g for g in R.read_jsonl(a.rulings) if g["prompt_id"] in prompts]

    probs, verdicts, agree, n_ok = Counter(), Counter(), [], 0
    md = ["# Ruling extraction pilot: review", "",
          "For each judgment: compare the ruling with the excerpt (click to open). Mark the line under it: "
          "OK / wrong verdict / facts reveal outcome / invented law / other.", ""]
    for i, g in enumerate(rows, 1):
        p = prompts[g["prompt_id"]]
        r = R.parse_json(g.get("raw")) if g.get("raw") else g.get("parsed")
        pr = R.quality_problems(p, r, g.get("finish_reason"))
        meta = p.get("meta", {})
        md += [f"## {i}. {p['source_ids'][0]} · {meta.get('court')} · {meta.get('year')} · "
               f"{meta.get('case_type')}", ""]
        if r is None:
            md += ["_could not parse JSON_", "", "```", (g.get("raw") or "")[:1500], "```"]
            probs["json"] += 1
        elif r.get("skip"):
            md += [f"_skipped by the model: {r.get('reason', '')}_"]
            probs["skipped"] += 1
        else:
            law = r.get("applicable_law")
            law = ", ".join(law) if isinstance(law, list) else str(law)
            md += [f"**Facts (model input later):** {r.get('facts')}", "",
                   f"**Findings of fact:** {r.get('findings_of_fact')}", "",
                   f"**Applicable law:** {law or '(none named)'}", "",
                   f"**Reasoning:** {r.get('reasoning')}", "",
                   f"**Verdict:** {r.get('verdict')}  ·  old rule-based label: {meta.get('rule_verdict')}", "",
                   f"**Remedy:** {r.get('remedy')}", "",
                   f"**Key holding:** {r.get('key_holding')}", "",
                   f"Automatic checks: {', '.join(pr) if pr else 'all passed'}"
                   + (f" (attempts: {g.get('attempts')})" if g.get("attempts", 1) > 1 else "")]
            verdicts[r.get("verdict")] += 1
            if meta.get("rule_verdict") not in (None, "", "Unknown"):
                agree.append(r.get("verdict") == meta.get("rule_verdict"))
            n_ok += not pr
            for x in pr:
                probs[x] += 1
        excerpt = R.ruling_source(p)
        md += ["", "<details><summary>judgment excerpt Qwen read</summary>", "", excerpt[:6000], "", "</details>", "",
               "Reviewer: ☐ OK ☐ wrong verdict ☐ facts reveal outcome ☐ invented law ☐ other — note:", "", "---"]

    summary = [f"Rulings: {len(rows)}   passed all checks: {n_ok} ({n_ok / max(1, len(rows)):.0%})",
               f"Problems: {dict(probs.most_common()) or 'none'}",
               f"Verdicts: {dict(verdicts.most_common())}",
               f"Agreement with the old rule-based verdict (where it was known): "
               f"{sum(agree)}/{len(agree)} ({sum(agree) / max(1, len(agree)):.0%})"]
    md[2:2] = summary + [""]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(summary))
    print("review file:", a.out)


if __name__ == "__main__":
    main()
