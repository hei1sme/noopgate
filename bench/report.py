"""Build docs/REPORT.md, README.md and the figures from the saved result files. The two text files in
`docs/` hold the words, and every {name} in them is filled in here with a measured number."""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from noopgate.audit import interval, judge
from noopgate.stats import detectable_gain

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OWN = json.loads((HERE / "results" / "own_summary.json").read_text())
KNOWN = json.loads((HERE / "results" / "audit_known.json").read_text())
VERDICTS = json.loads((HERE / "results" / "verdicts.json").read_text())
HELD, NOT_HELD, UNCLEAR = "held up", "did not hold up", "not enough evidence"
DATA = {kind: json.loads((HERE / "results" / f"{kind}.json").read_text()) for kind in ("simulated", "trained")}
POOLS = json.loads((HERE / "results" / "pools.json").read_text())
RULES = list(DATA["simulated"]["table"]["noop loop"])
SHORT = {"keep-if-better": "naive", "2-SD margin": "margin", "plain Welch": "welch", "noopgate 5%": "gate5",
         "noopgate 1%": "gate1", "noopgate loop 5%": "gateloop"}
ZERO = {"simulated": "0", "trained": "no effect"}
SINGLE = {"momentum": "10000", "wider": "01000", "longer": "00100", "lower rate": "00010", "bigger batch": "00001"}


def cell(kind, setting, rule, key):
    return DATA[kind]["table"][setting][rule][key]


def kept(kind, setting, rule):
    """Mean and standard error of 'was this single edit kept', whatever its kind."""
    row = DATA[kind]["table"][setting][rule]
    return max((row[k] for k in ("noop_kept", "good_kept", "harmful_kept")), key=lambda c: c["mean"])


def pct(c, digits=1):
    return f"{100 * c['mean']:.{digits}f}%"


def pm(c, digits=2):
    return f"{c['mean']:.{digits}f} ± {c['se']:.{digits}f}"


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def single_table(kind):
    settings = list(DATA[kind]["table"])[:-2]
    pools = DATA["trained"]["pools"]
    head = ["Rule"] + ([f"+{s} SD" if s != "0" else "no effect" for s in settings] if kind == "simulated" else
                       [s if s == "no effect" else f"{s} ({pools[SINGLE[s]]['gain_in_sd']:+.2f} SD)" for s in settings])
    rows = [[r] + [pct(kept(kind, s, r)) for s in settings] + [f"{cell(kind, ZERO[kind], r, 'runs')['mean']:.1f}"] for r in RULES]
    return table(head + ["runs per no-effect edit"], rows)


def noop_table(kind):
    c = lambda r, k: cell(kind, "noop loop", r, k)
    return table(["Rule", "false keeps in 50 edits", "loops with at least one", "gain reported (SD), truth 0",
                  "loops with a false sealed claim", "runs in the loop"],
                 [[r, pm(c(r, "noop_kept")), pct(c(r, "any_noop_kept")), pm(c(r, "reported_gain")),
                   pct(c(r, "false_claim")), f"{c(r, 'runs')['mean']:.0f}"] for r in RULES])


def mixed_table(kind):
    c = lambda r, k: cell(kind, "mixed loop", r, k)
    good, bad = (5, 5) if kind == "simulated" else (3, 2)
    return table(["Rule", "true gain (SD)", "gain reported (SD)", f"real improvements kept, of {good}",
                  f"harmful edits kept, of {bad}", "no-effect edits kept", "runs in the loop"],
                 [[r, pm(c(r, "true_gain")), pm(c(r, "reported_gain")), pm(c(r, "good_kept")), pm(c(r, "harmful_kept")),
                   pm(c(r, "noop_kept")), f"{c(r, 'runs')['mean']:.0f}"] for r in RULES])


def runs_needed(gain, alpha, power=0.8):
    return next(k for k in range(2, 5000) if detectable_gain(1.0, k, alpha, power) <= gain)


def cost_table():
    alphas = [0.05, 0.01, 0.001]
    return table(["True gain"] + [f"alpha {a}" for a in alphas],
                 [[f"{g} SD"] + [str(runs_needed(g, a)) for a in alphas] for g in (0.25, 0.5, 1, 1.5, 2)])


def predictions():
    s, t = "simulated", "trained"
    both = lambda f: (f(s), f(t))
    first = both(lambda k: kept(k, ZERO[k], "keep-if-better")["mean"])
    gate = both(lambda k: kept(k, ZERO[k], "noopgate 5%")["mean"])
    anyk = both(lambda k: cell(k, "noop loop", "noopgate 5%", "any_noop_kept")["mean"])
    loop = both(lambda k: cell(k, "noop loop", "noopgate loop 5%", "any_noop_kept")["mean"])
    worst = both(lambda k: max(cell(k, "noop loop", r, "false_claim")["mean"] for r in RULES))
    cost = both(lambda k: cell(k, "noop loop", "noopgate 5%", "runs")["mean"] / cell(k, "noop loop", "keep-if-better", "runs")["mean"])
    miss = 1 - kept(s, "1", "noopgate loop 5%")["mean"]
    p = lambda v: " / ".join(f"{100 * x:.1f}%" for x in v)
    rows = [
        ("1. keep-if-better keeps about half (45 to 55%) of no-effect edits", all(0.45 <= x <= 0.55 for x in first), p(first)),
        ("2. noopgate 5% keeps at most 6%", max(gate) <= 0.06, p(gate)),
        ("3a. noopgate 5% makes a false keep in most 50-edit loops", min(anyk) > 0.5, p(anyk)),
        ("3b. noopgate loop 5% does so in at most 6%", max(loop) <= 0.06, p(loop)),
        ("4. false sealed claims in at most 6%, for every rule (worst rule shown)", max(worst) <= 0.06, p(worst)),
        ("5. noopgate 5% costs at least 10 times the runs", min(cost) >= 10, " / ".join(f"{x:.1f}x" for x in cost)),
        ("6. noopgate loop 5% misses more than half of 1-SD improvements (simulated)", miss > 0.5, f"{100 * miss:.1f}%"),
    ]
    return "\n".join(["| Prediction | Result (simulated / trained) | Held? |", "|---|---:|---|"] +
                     [f"| {a} | {c} | {'yes' if b else '**no**'} |" for a, b, c in rows])


def share(cell):
    return f"{100 * cell[0]:.0f}% ({100 * cell[1]:.0f} to {100 * cell[2]:.0f}%)"


def own_table():
    return table(["Task", "loops", "kept changes", HELD, NOT_HELD, UNCLEAR],
                 [[t, str(o["loops"]), str(o["changes"])] + [share(o["share"][v]) for v in (HELD, NOT_HELD, UNCLEAR)] for t, o in OWN.items()])


def shrink_table():
    rows = []
    for t, o in OWN.items():
        far = f"{o['truth']:.4f} ({100 * o['truth'] / o['claimed']:.0f}%)" if "truth" in o else "not run"
        rows.append([t, f"{o['claimed']:.4f}", f"{o['measured']:.4f} ({100 * o['ratio'][0]:.0f}%)", far, f"{o['median_step_in_sd']:.1f}"])
    return table(["Task", "gain claimed by the loop", "gain on the 10 audit seeds", "gain on 100 further seeds", "median claimed step, in SDs of the seed noise"], rows)


def really_table():
    rows = []
    for t, o in OWN.items():
        for v, c in o.get("what_they_really_do", {}).items():
            rows.append([f"{t}: {v}", str(c["helps"]), str(c["harms"]), str(c["too small to tell"])])
    return table(["Verdict from 10 seeds", "helps", "harms", "still too small to tell"], rows)


def known_table():
    rows = []
    for r in KNOWN:
        for kind, c in r["verdicts"].items():
            n = sum(c.values())
            rows.append([f"{r['seeds']} seeds, {kind}", f"{n:,}"] + [f"{100 * c[v] / n:.1f}%" for v in (HELD, NOT_HELD, UNCLEAR)])
    return table(["Audit seeds and true effect", "kept changes", HELD, NOT_HELD, UNCLEAR], rows)


PUBLIC = [("ladder-l2", "autoresearch-ladder, level 2", "test accuracy"), ("ladder-l3", "autoresearch-ladder, level 3", "test accuracy"),
          ("cpu-lm", "autoresearch-cpu", "bits per byte"), ("micrograd", "autoresearch-and-micrograd", "hinge loss"),
          ("mnist", "mnist-autoresearch", "error rate")]


def seed_noise(folder):
    """SD of the score between the new seeds, for every version of a public loop."""
    scores = {}
    for line in (ROOT / "audits" / folder / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["seed"] >= 5000:  # leave out the author's own seed
            scores.setdefault(r["version"], []).append(r["score"])
    return [float(np.std(scores[v], ddof=1)) for v in sorted(scores)]


def public_results():
    """The saved audits. `step` is the claimed gain in SDs of the seed noise, averaged over the two versions compared."""
    out = {}
    for folder, name, unit in PUBLIC:
        r = json.loads((ROOT / "audits" / folder / "audit.json").read_text()) | {"name": name, "unit": unit}
        sd = seed_noise(folder)
        for c in r["changes"]:
            c["step"] = c["claimed"] / ((sd[c["change"] - 1] ** 2 + sd[c["change"]] ** 2) / 2) ** 0.5
        out[folder] = r
    return out


def count(changes, verdict):
    return sum(c["verdict"] == verdict for c in changes)


def public_table():
    rows = []
    for r in PUBLIC_RESULTS.values():
        t = r["total"]
        rows.append([r["name"], str(len(r["changes"]) + len(r["could_not_run"]))] + [str(count(r["changes"], v)) for v in (HELD, NOT_HELD, UNCLEAR)] +
                    [str(r["failed_runs"]), f"{t['claimed']:.3f} {r['unit']}", f"{t['gain']:.3f} ({t['low']:.3f} to {t['high']:.3f})", f"{100 * t['gain'] / t['claimed']:.0f}%"])
    return table(["Loop", "kept changes", HELD, NOT_HELD, UNCLEAR, "failed runs", "gain claimed by the loop", "gain on 10 new seeds (95%)", "share of the claim"], rows)


def public_changes():
    rows = []
    for r in PUBLIC_RESULTS.values():
        for c in r["changes"]:
            note = "wider conv layers" if c["note"] == "conv_channels" else c["note"].replace(" REVISIT", "")
            rows.append([f"{r['name']}: {note}", f"{c['claimed']:+.4f}", f"{c['step']:.1f}", f"{c['gain']:+.4f} ({c['low']:+.4f} to {c['high']:+.4f})",
                         f"{c['seeds_better']} of {len(c['gains'])}", c["verdict"]])
    return table(["Kept change", "claimed gain", "claim in SDs of the seed noise", "gain on 10 new seeds (95%)", "seeds better", "verdict"], rows)


def public_values():
    changes = [c for r in PUBLIC_RESULTS.values() for c in r["changes"]]
    big, small = [c for c in changes if c["step"] >= 1], [c for c in changes if c["step"] < 1]
    share = [r["total"]["gain"] / r["total"]["claimed"] for r in PUBLIC_RESULTS.values()]
    # The first 8 runs of the cpu-lm audit were slowed down. They belong to its first two seeds, so judge it without them too.
    cpu = PUBLIC_RESULTS["cpu-lm"]
    later = judge([{"note": c["note"], "claimed": c["claimed"], "gains": c["gains"][2:]} for c in cpu["changes"]])
    whole = interval([sum(g) for g in zip(*(c["gains"][2:] for c in cpu["changes"]))])
    scores = [json.loads(line) for line in (ROOT / "audits" / "cpu-lm" / "runs.jsonl").read_text().splitlines()]
    start = [r["score"] for r in scores if r["version"] == 0][2:]
    out = {
        "cpu_start": f"{np.mean(start):.2f}", "public_table": public_table(), "public_changes": public_changes(), "pub_n": str(len(changes)),
        "pub_held": str(count(changes, HELD)), "pub_not": str(count(changes, NOT_HELD)), "pub_unclear": str(count(changes, UNCLEAR)),
        "pub_low": f"{100 * min(share):.0f}%", "pub_high": f"{100 * max(share):.0f}%",
        "pub_big": str(len(big)), "pub_big_held": str(count(big, HELD)), "pub_small": str(len(small)), "pub_small_held": str(count(small, HELD)),
        "pub_runs": str(sum(len((ROOT / "audits" / f / "runs.jsonl").read_text().splitlines()) for f in PUBLIC_RESULTS)),
        "cpu_later_held": str(count(later, HELD)), "cpu_later_gain": f"{whole[0]:.2f}", "cpu_later_low": f"{whole[1]:.2f}", "cpu_later_high": f"{whole[2]:.2f}",
        "cpu_same": "the same" if [c["verdict"] for c in later] == [c["verdict"] for c in cpu["changes"]] else "different",
    }
    for folder, r in PUBLIC_RESULTS.items():  # for example {ladder_l3_5_claimed}
        k = folder.replace("-", "_")
        out |= {f"{k}_gain": f"{r['total']['gain']:.2f}"}
        out |= {f"{k}_{c['change']}_{key}": f"{c[key]:+.4f}" for c in r["changes"] for key in ("claimed", "gain")}
    return out


PUBLIC_RESULTS = public_results()


def audit_predictions():
    text = lambda f: " / ".join(f(o) for o in OWN.values())
    planted = sum(o["loops_with_planted_held_up"] for o in OWN.values())
    rows = [
        ("1. fewer than half of the kept changes hold up, in every task", all(o["share"][HELD][0] < 0.5 for o in OWN.values()),
         text(lambda o: f"{100 * o['share'][HELD][0]:.0f}%")),
        ("2. the re-measured gain is smaller than the claimed gain, in every task", all(o["measured"] < o["claimed"] for o in OWN.values()),
         text(lambda o: f"{100 * o['ratio'][0]:.0f}% of the claim")),
        (f"3. a planted no-effect edit holds up in at most 3 of {sum(o['loops'] for o in OWN.values())} loops", planted <= 3, str(planted)),
        ("4. not enough evidence is more common than did not hold up, in every task",
         all(o["verdicts"][UNCLEAR] > o["verdicts"][NOT_HELD] for o in OWN.values()),
         text(lambda o: f"{o['verdicts'][UNCLEAR]} against {o['verdicts'][NOT_HELD]}")),
    ]
    return "\n".join([f"| Prediction | Result ({' / '.join(OWN)}) | Held? |", "|---|---|---|"] +
                     [f"| {a} | {c} | {'yes' if b else '**no**'} |" for a, b, c in rows])


def audit_figure():
    """One stacked bar per task and per public loop: what the audit says about the changes the loops kept."""
    ink, soft, colors = "#152344", "#4A5A78", {HELD: "#214CE8", UNCLEAR: "#A8C2EB", NOT_HELD: "#152344"}
    plt.rcParams.update({"font.family": ["Manrope", "DejaVu Sans"], "axes.facecolor": "#EDF1F5", "font.size": 9, "text.color": ink})
    fig, ax = plt.subplots(figsize=(9, 4.3), facecolor="#EDF1F5")
    bars = [(f"{t} ({o['changes']} kept changes)", {v: 100 * o["share"][v][0] for v in colors}, "{:.0f}%".format) for t, o in OWN.items()]
    for r in PUBLIC_RESULTS.values():  # few changes per loop, so the labels are counts
        n = len(r["changes"])
        bars.append((f"{r['name']} ({n})", {v: 100 * count(r["changes"], v) / n for v in colors}, lambda w, n=n: f"{w * n / 100:.0f}"))
    rows = [y + 0.4 + (y >= len(OWN)) * 1.1 for y in range(len(bars))]
    for y, (_, widths, label) in zip(rows, bars):
        left = 0
        for v, width in widths.items():
            ax.barh(y, width, left=left, height=0.6, color=colors[v], edgecolor="#EDF1F5", linewidth=2)
            if width > 4:
                ax.text(left + width / 2, y, label(width), ha="center", va="center", color=ink if v == UNCLEAR else "white")
            left += width
    for v, color in colors.items():
        ax.plot([], [], "s", color=color, markersize=8, label=v)
    for y, title in ((rows[0], "Our own scripted loops, share of kept changes"), (rows[len(OWN)], "Loops published by others, number of kept changes")):
        ax.text(0, y - 0.45, title, color=soft, va="bottom")
    ax.set_yticks(rows, [name for name, _, _ in bars])
    ax.set_ylim(rows[-1] + 0.5, rows[0] - 1)
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.tick_params(length=0, colors=ink)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, frameon=False, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "audit.png", dpi=160)


def figure():
    """Three panels, one row per rule: false keeps, missed improvements, runs."""
    ink, soft, blue = "#152344", "#4A5A78", "#214CE8"
    kind = "trained"
    panels = [
        ("False keeps\nin 50 no-effect edits", [cell(kind, "noop loop", r, "noop_kept")["mean"] for r in RULES], "{:.2f}"),
        ("Real improvements missed\n(of 3, mixed loop)", [3 - cell(kind, "mixed loop", r, "good_kept")["mean"] for r in RULES], "{:.2f}"),
        ("Training runs\nfor 50 edits", [cell(kind, "noop loop", r, "runs")["mean"] for r in RULES], "{:.0f}"),
    ]
    plt.rcParams.update({"font.family": ["Manrope", "DejaVu Sans"], "axes.facecolor": "#EDF1F5", "font.size": 9, "text.color": ink})
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), sharey=True, facecolor="#EDF1F5")
    for ax, (title, values, form) in zip(axes, panels):
        ax.barh(range(len(RULES)), values, height=0.5, color=blue)
        for y, v in enumerate(values):
            ax.text(v + max(values) * 0.03, y, form.format(v), va="center", color=ink)
        ax.set_title(title, loc="left", fontsize=9, color=ink)
        ax.set_xlim(0, max(values) * 1.25)
        ax.set_xticks([])
        ax.set_yticks(range(len(RULES)), RULES)
        ax.tick_params(length=0, colors=ink)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#A8C2EB")
    axes[0].invert_yaxis()
    fig.text(0.01, 0.01, "Averages over 2,000 loops, scores from real training runs of a small network on digits.", color=soft, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ROOT / "docs" / "results.png", dpi=160)


def values():
    out = {
        "single_simulated": single_table("simulated"), "single_trained": single_table("trained"),
        "noop_simulated": noop_table("simulated"), "noop_trained": noop_table("trained"),
        "mixed_simulated": mixed_table("simulated"), "mixed_trained": mixed_table("trained"),
        "cost_table": cost_table(), "predictions": predictions(),
        "pool_runs": f"{POOLS['runs_per_pool']:,}", "all_runs": f"{32 * POOLS['runs_per_pool']:,}",
        "base_mean": f"{100 * DATA['trained']['pools']['00000']['val_mean']:.1f}%",
        "base_sd": f"{100 * DATA['trained']['pools']['00000']['val_sd']:.1f}",
        "demo": (HERE / "results" / "demo.txt").read_text().strip(),
    }
    k10 = next(r for r in KNOWN if r["seeds"] == 10)
    none = k10["verdicts"]["no effect"]
    total = lambda f: sum(f(o) for o in OWN.values())
    out |= {
        "own_table": own_table(), "shrink_table": shrink_table(), "really_table": really_table(), "known_table": known_table(),
        "audit_predictions": audit_predictions(), "finished_loop": (HERE / "results" / "finished_loop.txt").read_text().strip(),
        "own_changes": str(total(lambda o: o["changes"])), "own_loops": str(total(lambda o: o["loops"])),
        "own_held": str(total(lambda o: o["verdicts"][HELD])), "own_unclear": str(total(lambda o: o["verdicts"][UNCLEAR])),
        "own_nothold": str(total(lambda o: o["verdicts"][NOT_HELD])),
        "own_held_pct": f"{100 * total(lambda o: o['verdicts'][HELD]) / total(lambda o: o['changes']):.0f}%",
        "planted_kept": str(total(lambda o: sum(o["planted"].values()))), "planted_held": str(total(lambda o: o["planted"][HELD])),
        "same_n": str(total(lambda o: o["same_code_checks"])), "same_small": str(total(lambda o: o["same_code_small_p"])),
        "same_pct": f"{100 * total(lambda o: o['same_code_small_p']) / total(lambda o: o['same_code_checks']):.1f}%",
        "known_loops": f"{k10['loops']:,}", "known_claimed": f"{k10['claimed_gain']:.2f}", "known_measured": f"{k10['measured_gain']:.2f}",
        "known_true": f"{k10['true_gain']:.2f}", "known_wrong": f"{100 * k10['loops_with_a_wrong_held_up']:.1f}%",
        "known_useless": f"{100 * sum(none.values()) / sum(sum(c.values()) for c in k10['verdicts'].values()):.0f}%",
        "worst_held": f"{100 * max(r['loops_wrong_held'] for r in VERDICTS):.1f}%",
        "worst_not": f"{100 * max(r['loops_wrong_not_held'] for r in VERDICTS):.1f}%",
    }
    out |= public_values()
    for t, o in OWN.items():
        out |= {f"{t}_held": f"{100 * o['share'][HELD][0]:.0f}%", f"{t}_ratio": f"{100 * o['ratio'][0]:.0f}%", f"{t}_changes": str(o["changes"]),
                f"{t}_step": f"{o['median_step_in_sd']:.1f}"}
        if "truth" in o:
            u = o["what_they_really_do"][UNCLEAR]
            out |= {f"{t}_true_ratio": f"{100 * o['truth'] / o['claimed']:.0f}%", f"{t}_unclear_helps": str(u["helps"]), f"{t}_unclear": str(sum(u.values()))}
    for kind in DATA:
        for rule, s in SHORT.items():
            k = kind[0] + "_" + s
            c = lambda setting, key: cell(kind, setting, rule, key)
            out |= {
                f"{k}_first": pct(kept(kind, ZERO[kind], rule)), f"{k}_keeps": f"{c('noop loop', 'noop_kept')['mean']:.2f}",
                f"{k}_any": pct(c("noop loop", "any_noop_kept"), 0), f"{k}_said": f"{c('noop loop', 'reported_gain')['mean']:.2f}",
                f"{k}_runs": f"{c('noop loop', 'runs')['mean']:.0f}", f"{k}_claim": pct(c("noop loop", "false_claim")),
                f"{k}_true": f"{c('mixed loop', 'true_gain')['mean']:.2f}", f"{k}_msaid": f"{c('mixed loop', 'reported_gain')['mean']:.2f}",
                f"{k}_good": f"{c('mixed loop', 'good_kept')['mean']:.2f}", f"{k}_bad": f"{c('mixed loop', 'harmful_kept')['mean']:.2f}",
                f"{k}_times": f"{c('noop loop', 'runs')['mean'] / cell(kind, 'noop loop', 'keep-if-better', 'runs')['mean']:.0f}",
            }
    for rule, s in SHORT.items():
        out[f"s_{s}_find1"] = pct(kept("simulated", "1", rule), 0)
    return out


def fill(source, target, words):
    text = source.read_text()
    unknown = set(re.findall(r"\{(\w+)\}", text)) - words.keys() - {"src", "seed"}
    if unknown:
        raise SystemExit(f"{source.name} asks for unknown values: {sorted(unknown)}")
    target.write_text(re.sub(r"\{(\w+)\}", lambda m: words.get(m[1], m[0]), text))
    print("wrote", target.relative_to(ROOT))


if __name__ == "__main__":
    words = values()
    figure()
    audit_figure()
    fill(ROOT / "docs" / "report_text.md", ROOT / "docs" / "REPORT.md", words)
    fill(ROOT / "docs" / "readme_text.md", ROOT / "README.md", words)
