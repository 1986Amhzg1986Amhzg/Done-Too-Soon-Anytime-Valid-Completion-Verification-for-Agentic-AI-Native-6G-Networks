#!/usr/bin/env python3
"""Reproduce every number and figure of the paper with one command.

    python reproduce.py                  # download the data if needed, re-run, redraw, compare
    python reproduce.py --no-download    # data/ is already in place
    python reproduce.py --no-figures     # numbers only
    python reproduce.py --compare-only   # only compare an existing rerun/ with the published files

All outputs go to rerun/, so the published files in results/ and paper_figs/ are
never overwritten. The script ends by comparing the re-computed tables with the
published ones and prints REPRODUCED or MISMATCH.
"""
import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLISHED = Path("results")
RERUN = Path("rerun")
TABLES = ["summary_pooled.csv", "summary_by_kpi.csv", "calibration.csv", "episodes.csv.gz", "cooper_kpis.csv.gz"]
NEEDED = ["verify.py", "run_experiments.py", "figures.py", "download_data.py"]

# Table 4 of the paper: the rules shown and, per tier, the window of the "single short look"
TABLE4 = [("peek", "Peek"), ("single", "Single short look"), ("peek_ci", "Peek + fixed-n CI"), ("sprt", "SPRT"),
          ("cusum", "CUSUM"), ("bet_naive", "Betting, no blocking"), ("bet_cal", "Proposed verifier")]
SINGLE = {"A": "fixed_24", "B": "fixed_30", "C": "fixed_120", "D": "fixed_30"}


def say(msg=""):
    print(msg, flush=True)


def run(args, title):
    say("\n=== %s\n$ python %s" % (title, " ".join(args)))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", PYTHONHASHSEED="0", PYTHONUNBUFFERED="1")
    t0 = time.time()
    p = subprocess.Popen([sys.executable] + args, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, universal_newlines=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print("  " + line.rstrip(), flush=True)
    if p.wait() != 0:
        say("\nFAILED: %s (exit code %s). The lines above show the error." % (args[0], p.returncode))
        sys.exit(1)
    say("--- done in %.0f s" % (time.time() - t0))


def compare(name):
    """Return (message, ok) comparing results/<name> with rerun/results/<name>."""
    import numpy as np
    import pandas as pd
    a_path, b_path = PUBLISHED / name, RERUN / "results" / name
    if not a_path.exists():
        return "not in results/ (skipped)", None
    if not b_path.exists():
        return "missing from rerun/results/", False
    a, b = pd.read_csv(a_path), pd.read_csv(b_path)
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return "different columns or size %s vs %s" % (a.shape, b.shape), False
    diff = 0
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            same = np.isclose(x.to_numpy(float), y.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True)
        else:
            same = (x.astype(str) == y.astype(str)).to_numpy()
        diff += int((~same).sum())
    if diff:
        return "%d of %d values differ" % (diff, a.size), False
    return "identical (%d rows)" % len(a), True


def table4(path):
    """Print the re-computed Table 4 (false declarations and power, by tier)."""
    import pandas as pd
    if not path.exists():
        return
    p = pd.read_csv(path)
    if not {"tier", "rule", "FDR", "power"} <= set(p.columns):
        return
    rows = []
    for tier, g in p.groupby("tier"):
        g = g.set_index("rule")
        for key, label in TABLE4:
            rule = SINGLE.get(str(tier)[:1], "") if key == "single" else key
            if rule in g.index:
                rows.append({"tier": str(tier)[:1], "rule": label,
                             "FDR": g.loc[rule, "FDR"] * 100, "power": g.loc[rule, "power"] * 100})
    if not rows:
        return
    t = pd.DataFrame(rows)
    order = [label for _, label in TABLE4]
    for col, title in (("FDR", "False declarations (%) among failing intents"), ("power", "Power (%) among fulfilled intents")):
        piv = t.pivot(index="rule", columns="tier", values=col).reindex(order).round(2)
        say("\n%s, re-computed (Table 4):" % title)
        say(piv.to_string())


def compare_figures():
    """Informational: compare redrawn figures with paper_figs/ pixel by pixel."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return
    pub = sorted(Path("paper_figs").glob("*.png"))
    if not pub:
        return
    say("\n=== Figures (redrawn in rerun/figures, compared with paper_figs)")
    for f in pub:
        g = RERUN / "figures" / f.name
        if not g.exists():
            say("  %-32s not redrawn" % f.name)
            continue
        a = np.asarray(Image.open(f).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(g).convert("RGB"), dtype=np.int16)
        if a.shape == b.shape and not np.abs(a - b).any():
            say("  %-32s identical" % f.name)
        else:
            say("  %-32s redrawn; pixels differ slightly (another Matplotlib version or fonts)" % f.name)


def main():
    ap = argparse.ArgumentParser(description="Reproduce the paper's results and compare them with the published files.")
    ap.add_argument("--no-download", action="store_true", help="skip download_data.py")
    ap.add_argument("--no-figures", action="store_true", help="skip figures.py")
    ap.add_argument("--compare-only", action="store_true", help="only compare rerun/ with the published files")
    a = ap.parse_args()
    os.chdir(str(ROOT))
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    missing = [f for f in NEEDED if not Path(f).exists()] + ([] if PUBLISHED.is_dir() else ["results/"])
    if missing:
        say("Missing in this folder: " + ", ".join(missing))
        say("Run this script from the repository folder, next to run_experiments.py and results/.")
        sys.exit(1)
    try:
        import matplotlib
        import numpy
        import pandas
        import scipy
    except ImportError as e:
        say("Missing package (%s). Run:  pip install -r requirements.txt" % e)
        sys.exit(1)
    say("Python %s on %s | numpy %s | pandas %s | scipy %s | matplotlib %s" % (
        platform.python_version(), platform.system(), numpy.__version__, pandas.__version__,
        scipy.__version__, matplotlib.__version__))

    t0 = time.time()
    if not a.compare_only:
        if not a.no_download:
            run(["download_data.py", "--data", "data"], "1/3 Download the four public datasets (pinned versions)")
        run(["run_experiments.py", "data", (RERUN / "results").as_posix()], "2/3 Re-run the evaluation")
        if not a.no_figures:
            run(["figures.py", "data", (RERUN / "results").as_posix(), (RERUN / "figures").as_posix()],
                "3/3 Redraw the figures")

    table4(RERUN / "results" / "summary_pooled.csv")
    say("\n=== Tables (re-computed vs published in results/)")
    oks = []
    for name in TABLES:
        msg, ok = compare(name)
        say("  %-20s %s" % (name, msg))
        if ok is not None:
            oks.append(ok)
    compare_figures()
    good = bool(oks) and all(oks)
    if not a.compare_only:
        say("\nTotal time: %.1f min." % ((time.time() - t0) / 60))
    say("\nREPRODUCED: every re-computed table is identical to the published one." if good else
        "\nMISMATCH: see the lines above.")
    sys.exit(0 if good else 2)


if __name__ == "__main__":
    main()
