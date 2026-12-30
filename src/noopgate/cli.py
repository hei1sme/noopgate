"""Command line. Exit codes: 0 keep or confirmed, 1 discard or not confirmed, 2 could not decide."""
import argparse
import sys

from .log import LogError
from .project import Project, ProjectError

STEPS = {
    "init": "save the current files as the baseline and start the log",
    "measure": "run the unchanged code several times to learn its noise",
    "try": "test your edited files; keep them only if they beat the noise",
    "confirm": "open the sealed test, once, for the final code against the baseline",
    "log": "check the log and list every attempt",
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="noopgate", description=__doc__)
    parser.add_argument("-C", dest="folder", default=".", help="project folder (default: here)")
    commands = parser.add_subparsers(dest="step", required=True)
    for name, text in STEPS.items():
        sub = commands.add_parser(name, help=text)
        if name == "try":
            sub.add_argument("--note", default="", help="what you changed and why")
            sub.add_argument("--restore", action="store_true", help="after a discard, put the incumbent's files back")
    args = parser.parse_args(argv)
    try:
        return globals()[f"_{args.step}"](Project(args.folder), args)
    except (ProjectError, LogError, ValueError) as error:
        print(f"noopgate: {error}", file=sys.stderr)
        return 2


def _init(project, args):
    project.init()
    print("Baseline saved. Next: noopgate measure")
    return 0


def _measure(project, args):
    r = project.measure()["report"]
    print(f"Same code, {r['runs']} runs: mean {r['mean']:.4g}, spread (SD) {r['sd']:.3g}")
    print(f"The true SD is probably between {r['sd_low']:.3g} and {r['sd_high']:.3g}.")
    print(f"Two runs of identical code differed by up to {r['largest_gap']:.3g}.")
    for runs, gain in r["detectable"].items():
        print(f"With {runs} runs of each version, a true gain of about {gain:.3g} is found 80% of the time.")
    return 0


def _try(project, args):
    d = project.attempt(args.note)
    if "p" in d:
        print(f"{d['action'].upper()} attempt {d['attempt']}: change {d['gain']:+.4g}, p = {d['p']:.3g} "
              f"(needed {d['level']:.3g}), {d['runs']} runs. {d['reason'].capitalize()}.")
    else:
        print(f"DISCARD attempt {d['attempt']}: {d['reason']}")
    if d["action"] == "discard" and args.restore:
        project.restore()
        print("Working files are back to the incumbent. The attempt is saved in .noopgate/attempts.")
    return 0 if d["action"] == "keep" else 1


def _confirm(project, args):
    r = project.confirm()
    word = "CONFIRMED" if r["confirmed"] else "NOT CONFIRMED"
    print(f"{word}: change on the sealed test {r['gain']:+.4g}, p = {r['p']:.3g} (needed {r['level']:.3g}).")
    print("The sealed test is now used up. Report this number, not the scores seen during the loop.")
    return 0 if r["confirmed"] else 1


def _log(project, args):
    entries = project.log.read()
    done = {e["attempt"]: e for e in entries if e["event"] == "decision"}
    for e in entries:
        if e["event"] == "attempt":
            d = done.get(e["attempt"], {"action": "unfinished"})
            numbers = f"{d['gain']:+.4g}  p={d['p']:.3g}" if "p" in d else ""
            repeat = f"  (same code as attempt {e['same_code_as']})" if e["same_code_as"] else ""
            print(f"{e['attempt']:4}  {d['action']:10} {numbers:22} {e['note']}{repeat}")
    s = project.summary()
    print(f"Log is intact. {s['attempts']} attempts, {s['kept']} kept, {s['unfinished']} unfinished, {s['runs']} runs.")
    print(f"If no change helped, chance alone would keep up to about {s['false_keeps_if_nothing_helped']:.2g} of them.")
    if s["sealed"]:
        print(f"Sealed test: {'confirmed' if s['sealed']['confirmed'] else 'not confirmed'}, {s['sealed']['gain']:+.4g}.")
    else:
        print("Sealed test: opened, but no result was saved." if s["sealed_opened"] else "Sealed test: not opened.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
