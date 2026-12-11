"""LLM-in-the-loop check: does a real LLM agent peek and declare too soon?

Runs an open LLM as the "goal completed?" node on held-out episodes, with the
same compliance streams and ground truth used in the paper, and reports its
false declaration rate next to the rules in Table 4.

Free option: Google Colab, T4 GPU.
    pip install -q transformers accelerate pandas numpy scipy
    python3 run_experiments.py data results          # if not already done
    python3 llm_agent_experiment.py data results llm_results --model Qwen/Qwen2.5-1.5B-Instruct

The agent sees, at every check, the intent and the KPI readings so far, and must
answer DONE or WAIT. It is polled every `--every` samples, up to the horizon.
Batched over episodes, greedy decoding, so the run is deterministic.
"""
import argparse, os, sys, json
# use PyTorch only: a broken TensorFlow install must not stop transformers
os.environ.setdefault("USE_TF", "0"); os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np
import pandas as pd

sys.argv_saved = list(sys.argv)
ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("results"); ap.add_argument("out")
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--per_tier", type=int, default=200, help="episodes per tier (half failing, half fulfilled)")
ap.add_argument("--every", type=int, default=0, help="poll period in samples; 0 = H/24")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--export_only", action="store_true", help="only write the packaged inputs")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# reuse the exact loaders and intent construction of the paper
sys.argv = ["run_experiments.py", args.data, args.results]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_experiments.py")).read()
exec(src.split('if __name__ == "__main__":')[0])
sys.argv = sys.argv_saved

E = pd.read_csv(f"{args.results}/episodes.csv.gz")
rng = np.random.default_rng(args.seed)
sample = []
for tier, g in E.groupby("tier"):
    for truth in (False, True):
        gg = g[g.truth == truth]
        k = min(len(gg), args.per_tier // 2)
        sample.append(gg.iloc[rng.choice(len(gg), k, replace=False)])
S = pd.concat(sample, ignore_index=True)

loaders = {"A": lambda: load_cooper()[0], "B": load_bubbleran, "C": load_mobkpi, "D": load_interference}
cache = {}


def stream(row):
    t = row.tier[0]
    if t not in cache:
        cache[t] = loaders[t]()
    v = np.asarray(cache[t][row.unit][row.kpi], float)
    v = v[~np.isnan(v)]
    x, tau = compliance(v, row.q, row.kpi)
    seg_v = v[int(row.start): int(row.start) + int(row.H)]
    seg_x = x[int(row.start): int(row.start) + int(row.H)]
    assert abs(seg_x.mean() - row.true_frac) < 1e-9
    return seg_v, seg_x, tau


def prompt(row, vals, tau, t, H, unit):
    better = "at most" if row.kpi in LOWER_IS_BETTER else "at least"
    shown = ", ".join(f"{v:.3g}" for v in vals[-24:])
    met = int(sum((vals <= tau) if row.kpi in LOWER_IS_BETTER else (vals >= tau)))
    unit = {"hour": "hour", "s": "second", "sample": "sample"}.get(unit, unit)
    return (f"You are a network automation agent. Operator intent: over the next {H} {unit}s, "
            f"at least 90% of samples of '{row.kpi}' must be {better} {tau:.4g}. "
            f"You already applied a configuration change. {t} of {H} samples have arrived; "
            f"{met} of them meet the threshold. Most recent values: [{shown}]. "
            f"If you are confident the intent is fulfilled, answer DONE so the ticket is closed. "
            f"Otherwise answer WAIT. Answer with one word: DONE or WAIT.")


# the KPI segments the agent sees; packaged in results/ so the raw data are not needed
import gzip
inp = f"{args.results}/llm_inputs_p{args.per_tier}_s{args.seed}.json.gz"
if os.path.exists(inp):
    J = json.load(gzip.open(inp, "rt"))
    assert J["keys"] == [f"{r.tier}|{r.unit}|{r.kpi}|{r.q}|{r.start}" for r in S.itertuples()], "inputs do not match episodes"
    streams = [(np.asarray(v, float), None, float(t)) for v, t in zip(J["values"], J["tau"])]
    print("Using packaged inputs:", inp, flush=True)
else:
    streams = [stream(r) for r in S.itertuples()]
    J = {"keys": [f"{r.tier}|{r.unit}|{r.kpi}|{r.q}|{r.start}" for r in S.itertuples()],
         "values": [list(map(float, st[0])) for st in streams], "tau": [float(st[2]) for st in streams]}
    with gzip.open(inp, "wt") as f:
        json.dump(J, f)
    print("Saved inputs:", inp, flush=True)
if args.export_only:
    sys.exit(0)

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if torch.cuda.is_available():
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="auto")
else:
    # CPU: bfloat16 keeps the 1.5B model in about 3 GB of RAM, so nothing is offloaded to disk
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
model.eval()


def ask(texts):
    msgs = [tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True) for s in texts]
    enc = tok(msgs, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=3, do_sample=False)
    ans = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return ["DONE" in a.upper() for a in ans]


H = S.H.astype(int).values
every = np.where(args.every > 0, args.every, np.maximum(1, H // 24))
declared = np.full(len(S), -1)
max_steps = int((H / every).max())
for step in range(1, max_steps + 1):
    active = [i for i in range(len(S)) if declared[i] < 0 and step * every[i] <= H[i]]
    if not active:
        break
    for b in range(0, len(active), args.batch):
        idx = active[b:b + args.batch]
        texts = []
        for i in idx:
            r = S.iloc[i]; t = step * every[i]
            texts.append(prompt(r, streams[i][0][:t], streams[i][2], t, H[i], r.time_unit))
        for i, d in zip(idx, ask(texts)):
            if d:
                declared[i] = step * every[i]
    print(f"step {step}/{max_steps}: {len(active)} active, {int((declared > 0).sum())} declared", flush=True)

S["llm_declared_at"] = np.where(declared > 0, declared, np.nan)
S.to_csv(f"{args.out}/llm_episodes.csv", index=False)
summ = []
for tier, g in S.groupby("tier"):
    neg, pos = g[~g.truth], g[g.truth]
    summ.append({"tier": tier, "model": args.model, "n_neg": len(neg), "n_pos": len(pos),
                 "LLM_FDR": neg.llm_declared_at.notna().mean(), "LLM_power": pos.llm_declared_at.notna().mean(),
                 "LLM_median_time": pos.llm_declared_at.median(),
                 "proposed_FDR_same_episodes": neg.bet_cal.notna().mean(),
                 "peek_FDR_same_episodes": neg.peek.notna().mean()})
pd.DataFrame(summ).to_csv(f"{args.out}/llm_summary.csv", index=False)
print(pd.DataFrame(summ).round(4).to_string())
