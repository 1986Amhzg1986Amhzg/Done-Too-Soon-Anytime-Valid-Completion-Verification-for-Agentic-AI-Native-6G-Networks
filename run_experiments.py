"""Reproduces every number in the paper.

Usage: python3 run_experiments.py <data_dir> <out_dir>
Seeds are fixed; no randomness is used except for the cell/file split, which is
deterministic (alternating after sorting).
"""
import sys, os, glob, json, re
import numpy as np
import pandas as pd
from verify import (fixed_window, peeking, peeking_ci, betting_verifier,
                    integrated_act, sprt, cusum)

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
P0 = 0.90
QS = [0.05, 0.10, 0.15, 0.20]  # threshold quantiles -> long-run compliance ~0.95..0.80
ALPHA = 0.05


# ------------------------------------------------------------------ loaders
def load_cooper():
    tr = pd.read_csv(glob.glob(f"{DATA}/*train_data.csv")[0])
    te = pd.read_csv(glob.glob(f"{DATA}/*test_data.csv")[0])
    d = pd.concat([tr, te], ignore_index=True)
    d["day"] = d.datetime.str.slice(4, 6).astype(int)
    d["hour"] = d.datetime.str.slice(7, 9).astype(int)
    d["t"] = (d.day - 1) * 24 + d.hour
    d = d.sort_values(["LocalCellName", "t"])
    with np.errstate(divide="ignore", invalid="ignore"):
        d["DL throughput"] = np.where(d.ThpTimeDl > 0, d.ThpVolDl / d.ThpTimeDl * 1000, np.nan)
        d["RRC setup success"] = np.where(d["RRC.ConnEstabAtt"] > 0,
                                          d["RRC.ConnEstabSucc"] / d["RRC.ConnEstabAtt"], np.nan)
        bins = d[[f"CARR.WBCQIDist.Bin{i}" for i in range(16)]].values
        tot = bins.sum(1)
        d["Mean CQI"] = np.where(tot > 0, (bins * np.arange(16)).sum(1) / tot, np.nan)
    topo = pd.read_csv(glob.glob(f"{DATA}/*topology.csv")[0])
    series = {}
    for cell, g in d.groupby("LocalCellName"):
        series[cell] = {k: g[k].values for k in ["DL throughput", "RRC setup success", "Mean CQI"]}
    return series, topo, d


def parse_rate(v):
    if isinstance(v, (int, float)):
        return float(v)
    m = re.match(r"([0-9.]+)\s*([kMG]?)", str(v))
    if not m:
        return np.nan
    return float(m.group(1)) * {"": 1, "k": 1e3, "M": 1e6, "G": 1e9}[m.group(2)]


def load_bubbleran():
    series = {}
    for f in sorted(glob.glob(f"{DATA}/otd/**/ran-kpi-configuration/data/raw/**/*.csv", recursive=True)):
        x = pd.read_csv(f)
        key = os.path.relpath(f, f"{DATA}/otd").replace("\\", "/").split("raw/")[1]
        bitrate = np.asarray(x.dl_bitrate.map(parse_rate), float) / 1e6
        with np.errstate(divide="ignore", invalid="ignore"):
            bler = np.where((x.dl_ack + x.dl_nack) > 0, x.dl_nack / (x.dl_ack + x.dl_nack), np.nan)
        active = bitrate > 0  # keep only seconds with an active DL session
        series[key] = {"DL bitrate": np.asarray(bitrate[active], float),
                       "DL MCS": pd.to_numeric(x.dl_mcs, errors="coerce").to_numpy(float)[active],
                       "DL BLER": np.asarray(bler, float)[active]}
    return series


def load_mobkpi():
    series = {}
    root = f"{DATA}/mob"
    for f in sorted(glob.glob(f"{root}/**/*iperf_tcp.csv", recursive=True)):
        x = pd.read_csv(f)
        key = os.path.relpath(f, root).replace("\\", "/")
        series[key] = {"TCP throughput": x["Iperf Bits per Second"].values / 1e6,
                       "TCP RTT": x["Iperf RTT"].values / 1000.0}
    for f in sorted(glob.glob(f"{root}/**/*iperf_udp.csv", recursive=True)):
        x = pd.read_csv(f)
        key = os.path.relpath(f, root).replace("\\", "/")
        series[key] = {"UDP throughput": x["Iperf Bits per Second"].values / 1e6}
    for f in sorted(glob.glob(f"{root}/**/*ping.csv", recursive=True)):
        x = pd.read_csv(f)
        key = os.path.relpath(f, root).replace("\\", "/")
        series[key] = {"Ping RTT": x["Ping Time (ms)"].values.astype(float)}
    for f in sorted(glob.glob(f"{root}/**/*rssi_position.csv", recursive=True)):
        x = pd.read_csv(f)
        key = os.path.relpath(f, root).replace("\\", "/")
        series[key] = {"RSRP": x["RSRP"].values.astype(float)}
    return series


def load_interference():
    """BubbleRAN n41 persistent-interference dataset (1 s). Each file is cut in
    half in time; first halves calibrate, second halves are evaluated."""
    series = {}
    root = glob.glob(f"{DATA}/otd/**/anomaly-detection-persistent-interference/data/raw", recursive=True)[0]
    for name in ["clean_data.csv", "anomalous_data.csv"]:
        x = pd.read_csv(f"{root}/{name}").sort_values("timestamp")
        kp = {"DL throughput (KPM)": x.kpm_drb_ue_thp_dl.to_numpy(float),
              "UL throughput (KPM)": x.kpm_drb_ue_thp_ul.to_numpy(float),
              "UL BLER": x.mac_ul_bler.to_numpy(float),
              "PUSCH SNR": x.mac_pusch_snr.to_numpy(float)}
        n = len(x) // 2
        series[f"{name}|1st"] = {k: v[:n] for k, v in kp.items()}
        series[f"{name}|2nd"] = {k: v[n:] for k, v in kp.items()}
    return series


LOWER_IS_BETTER = {"TCP RTT", "Ping RTT", "DL BLER", "UL BLER"}


# ------------------------------------------------------------------ episodes
def compliance(v, q, kpi):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 10:
        return None, None
    if kpi in LOWER_IS_BETTER:
        tau = np.quantile(v, 1 - q)
        return (v <= tau).astype(float), tau
    tau = np.quantile(v, q)
    if tau <= v.min():  # degenerate (on/off series): threshold on the 'on' part
        tau = np.quantile(v[v > v.min()], q)
    return (v >= tau).astype(float), tau


def calibrate_blocks(series, keys, kpis):
    """Block length b per KPI from calibration units only (median tau_int)."""
    out = {}
    for kpi in kpis:
        taus = []
        for k in keys:
            if kpi not in series[k]:
                continue
            for q in QS:
                x, _ = compliance(series[k][kpi], q, kpi)
                if x is not None and x.std() > 0:
                    taus.append(integrated_act(x))
        out[kpi] = int(np.ceil(np.median(taus))) if taus else 1
    return out


def episodes(series, kpis, H, step):
    for k in sorted(series):
        for kpi in kpis:
            if kpi not in series[k]:
                continue
            for q in QS:
                x, tau = compliance(series[k][kpi], q, kpi)
                if x is None or len(x) < H:
                    continue
                for s in range(0, len(x) - H + 1, step):
                    yield k, kpi, q, s, x[s:s + H]


MULTS = [1, 2, 3, 4, 6, 8]
CONFIGS = [(0.5, 0.5), (0.9, 0.5), (0.5, 0.9), (0.9, 0.9)]  # (prior mean, bet cap c)


def calibrate(series, kpis, H, step, b0):
    """On calibration units only: choose the plug-in prior and the smallest
    block multiplier m with false-declaration rate <= ALPHA, per KPI."""
    rows = []
    for k, kpi, q, s, seg in episodes(series, kpis, H, step):
        r = {"kpi": kpi, "truth": seg.mean() >= P0}
        for pm, c in CONFIGS:
            for m in MULTS:
                r[(pm, c, m)] = betting_verifier(seg, P0, ALPHA, b=m * b0[kpi], prior_mean=pm, c=c) is not None
        rows.append(r)
    df = pd.DataFrame(rows)
    choice, table = {}, []
    for kpi, g in df.groupby("kpi"):
        neg, pos = g[~g.truth], g[g.truth]
        best = None
        for pm, c in CONFIGS:
            for m in MULTS:
                fdr = neg[(pm, c, m)].mean() if len(neg) else 0.0
                pw = pos[(pm, c, m)].mean() if len(pos) else np.nan
                table.append({"kpi": kpi, "prior_mean": pm, "c": c, "mult": m, "b": m * b0[kpi],
                              "cal_FDR": fdr, "cal_power": pw, "n_neg": len(neg), "n_pos": len(pos)})
                if fdr <= ALPHA and (best is None or (pw if pw == pw else 0) > best[3] + 1e-12):
                    best = (pm, c, m, pw if pw == pw else 0)
        if best is None:
            best = (0.5, 0.5, MULTS[-1], 0)
        choice[kpi] = {"prior_mean": best[0], "c": best[1], "mult": best[2], "b": best[2] * b0[kpi]}
    return choice, pd.DataFrame(table)


def run_eval(name, series, kpis, H, step, fixed_ws, b0, choice, unit):
    rows = []
    for k, kpi, q, s, seg in episodes(series, kpis, H, step):
        ch = choice[kpi]
        r = {"tier": name, "unit": k, "kpi": kpi, "q": q, "start": s,
             "truth": seg.mean() >= P0, "true_frac": seg.mean(), "b0": b0[kpi], "b_sel": ch["b"]}
        for w in fixed_ws:
            r[f"fixed_{w}"] = fixed_window(seg, w, P0)
        r["peek"] = peeking(seg, P0)
        r["peek_ci"] = peeking_ci(seg, P0, ALPHA)
        r["sprt"] = sprt(seg, P0, ALPHA)
        r["cusum"] = cusum(seg, P0, ALPHA)
        r["bet_naive"] = betting_verifier(seg, P0, ALPHA, b=1, prior_mean=ch["prior_mean"], c=ch["c"])
        r["bet_cal"] = betting_verifier(seg, P0, ALPHA, b=ch["b"], prior_mean=ch["prior_mean"], c=ch["c"])
        for a in (0.01, 0.10, 0.20):
            r[f"bet_cal_a{a}"] = betting_verifier(seg, P0, a, b=ch["b"], prior_mean=ch["prior_mean"], c=ch["c"])
        for m in MULTS:
            r[f"bet_m{m}"] = betting_verifier(seg, P0, ALPHA, b=m * b0[kpi], prior_mean=ch["prior_mean"], c=ch["c"])
        rows.append(r)
    df = pd.DataFrame(rows)
    df["H"] = H
    df["time_unit"] = unit
    return df


def split_units(series):
    if all("|" in k for k in series):  # temporal halves (tier D)
        ks = sorted(series)
        return [k for k in ks if k.endswith("1st")], [k for k in ks if k.endswith("2nd")]
    return _split_by_type(series)


def _split_by_type(series):
    """Deterministic split, stratified by file type (which KPIs a unit carries):
    alternate units within each type after sorting."""
    groups = {}
    for k in sorted(series):
        groups.setdefault(tuple(sorted(series[k])), []).append(k)
    cal, ev = [], []
    for g in groups.values():
        cal += g[0::2]
        ev += g[1::2]
    return cal, ev


def rates(g, rules):
    neg, pos = g[~g.truth], g[g.truth]
    out = []
    for r in rules:
        out.append({"rule": r, "n_neg": len(neg), "n_pos": len(pos),
                    "FDR": neg[r].notna().mean() if len(neg) else np.nan,
                    "power": pos[r].notna().mean() if len(pos) else np.nan,
                    "median_ttd": pos.loc[pos[r].notna(), r].median() if len(pos) and pos[r].notna().any() else np.nan})
    return out


if __name__ == "__main__":
    meta, evals, caltabs = {}, [], []
    tiers = []
    cs, topo, raw = load_cooper()
    tiers.append(("A: Operator PM (hourly)", cs, ["DL throughput", "RRC setup success", "Mean CQI"], 168, 6, [1, 6, 24, 72, 168], "hour"))
    tiers.append(("B: Lab RAN (1 s)", load_bubbleran(), ["DL bitrate", "DL MCS", "DL BLER"], 300, 15, [5, 30, 120, 300], "s"))
    tiers.append(("C: 6G testbed mobility (~0.1 s)", load_mobkpi(), ["TCP throughput", "UDP throughput", "TCP RTT", "Ping RTT", "RSRP"], 600, 30, [5, 30, 120, 600], "sample"))
    tiers.append(("D: Lab n41, persistent interference (1 s)", load_interference(), ["DL throughput (KPM)", "UL throughput (KPM)", "UL BLER", "PUSCH SNR"], 300, 15, [5, 30, 120, 300], "s"))
    for name, series, kpis, H, step, fws, unit in tiers:
        cal, ev = split_units(series)
        b0 = calibrate_blocks(series, cal, kpis)
        choice, ctab = calibrate({k: series[k] for k in cal}, kpis, H, step, b0)
        ctab["tier"] = name
        caltabs.append(ctab)
        df = run_eval(name, {k: series[k] for k in ev}, kpis, H, step, fws, b0, choice, unit)
        evals.append(df)
        nmin = int(np.ceil(np.log(1 / ALPHA) / np.log(1 / P0)))
        meta.setdefault("floor", {"alpha": ALPHA, "p0": P0, "n_min_independent": nmin})
        meta[name] = {"T_min_raw": {k: nmin * choice[k]["b"] for k in kpis}, "H": H,"units_cal": len(cal), "units_eval": len(ev), "b0_tau_int": b0, "selected": choice,
                      "episodes": len(df), "negatives": int((~df.truth).sum()), "positives": int(df.truth.sum())}
    if True:
        raw.to_csv(f"{OUT}/cooper_kpis.csv.gz", index=False, columns=["LocalCellName", "t", "DL throughput", "RRC setup success", "Mean CQI", "CellUnavail.EnergySaving"])
    E = pd.concat(evals, ignore_index=True)
    E.to_csv(f"{OUT}/episodes.csv.gz", index=False)
    pd.concat(caltabs).to_csv(f"{OUT}/calibration.csv", index=False)
    base = ["peek", "peek_ci", "sprt", "cusum", "bet_naive", "bet_cal", "bet_cal_a0.01", "bet_cal_a0.1", "bet_cal_a0.2"] + [f"bet_m{m}" for m in MULTS]
    pooled, bykpi = [], []
    for tier, g in E.groupby("tier"):
        fx = sorted([c for c in g.columns if c.startswith("fixed_") and g[c].notna().any()], key=lambda c: int(c.split("_")[1]))
        for r in rates(g, fx + base):
            pooled.append({"tier": tier, **r})
        for kpi, gk in g.groupby("kpi"):
            for r in rates(gk, fx + base):
                bykpi.append({"tier": tier, "kpi": kpi, **r})
    pd.DataFrame(pooled).to_csv(f"{OUT}/summary_pooled.csv", index=False)
    pd.DataFrame(bykpi).to_csv(f"{OUT}/summary_by_kpi.csv", index=False)
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=2, default=float)
    print(json.dumps(meta, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(pooled).round(4).to_string())
