"""Turn results/own_<task>.json into results/own_summary.json, as fixed in audits/PLAN.md."""
import json
from pathlib import Path

import numpy as np

from noopgate.audit import HELD, NOT_HELD, UNCLEAR, interval, judge, paired_p

RESULTS = Path(__file__).resolve().parent / "results"
VERDICTS = (HELD, NOT_HELD, UNCLEAR)


def audit(loop):
    """The verdict for each kept change of one loop."""
    kept = loop["kept"]
    pairs = list(zip(kept, kept[1:]))
    if not pairs:
        return []
    out = judge([{"gains": np.subtract(b["audit"], a["audit"]).tolist(), "claimed": b["logged"] - a["logged"], "note": b["note"]}
                 for a, b in pairs])
    for r, (a, b) in zip(out, pairs):
        if b["truth"]:
            mean, low, high = interval(np.subtract(b["truth"], a["truth"]))
            r |= {"truth": mean, "truth_sign": "helps" if low > 0 else "harms" if high < 0 else "too small to tell"}
    return out


def spread(rng, loops, statistic, repeats=4000):
    """95% interval from drawing whole loops with replacement."""
    picks = rng.integers(len(loops), size=(repeats, len(loops)))
    values = [statistic([loops[i] for i in p]) for p in picks]
    return [float(x) for x in np.nanpercentile(values, [2.5, 97.5])]


def summary(task):
    rng = np.random.default_rng(1)
    loops = json.loads((RESULTS / f"own_{task}.json").read_text())["loops"]
    data = []
    for l in loops:
        first, last = l["kept"][0], l["kept"][-1]
        data.append({"changes": audit(l), "claimed": last["logged"] - first["logged"],
                     "measured": float(np.mean(last["audit"]) - np.mean(first["audit"])),
                     "truth": float(np.mean(last["truth"]) - np.mean(first["truth"])) if last["truth"] else None})
    changes = [c for d in data for c in d["changes"]]
    share = lambda v: lambda ds: sum(c["verdict"] == v for d in ds for c in d["changes"]) / max(1, sum(len(d["changes"]) for d in ds))
    ratio = lambda ds: sum(d["measured"] for d in ds) / sum(d["claimed"] for d in ds)
    planted = [c for c in changes if c["note"].startswith("no effect")]
    count = lambda cs: {v: sum(c["verdict"] == v for c in cs) for v in VERDICTS}
    same = [paired_p(np.subtract(v["audit"][5:], v["audit"][:5])) for l in loops for v in l["kept"]]
    start = loops[0]["kept"][0]  # every loop of a task starts from the same version and is audited on the same seeds
    sd = float(np.std(start["audit"] + start["truth"], ddof=1))
    out = {"loops": len(loops), "changes": len(changes), "verdicts": count(changes),
           "share": {v: [share(v)(data), *spread(rng, data, share(v))] for v in VERDICTS},
           "claimed": float(np.mean([d["claimed"] for d in data])), "measured": float(np.mean([d["measured"] for d in data])),
           "ratio": [ratio(data), *spread(rng, data, ratio)], "start_sd": sd,
           "median_step_in_sd": float(np.median([c["claimed"] for c in changes])) / sd,  # not in the plan, added to explain the results
           "planted": count(planted), "loops_with_planted_held_up": sum(any(c["verdict"] == HELD and c["note"].startswith("no effect") for c in d["changes"]) for d in data),
           "seen_worse_or_equal": sum(c["gain"] <= 0 for c in changes),
           "same_code_checks": len(same), "same_code_small_p": sum(p <= 0.05 for p in same)}
    if data[0]["truth"] is not None:
        out["truth"] = float(np.mean([d["truth"] for d in data]))
        out["what_they_really_do"] = {v: {s: sum(c["verdict"] == v and c["truth_sign"] == s for c in changes)
                                          for s in ("helps", "harms", "too small to tell")} for v in VERDICTS}
    return out


if __name__ == "__main__":
    out = {t: summary(t) for t in ("digits", "table", "text") if (RESULTS / f"own_{t}.json").exists()}
    (RESULTS / "own_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
