"""
X-TimeAD experiments.

PART = "main": every SMD machine in MACHINES
    X-TimeAD (default configuration) + Isolation Forest, PCA, LSTM-AE, USAD under one protocol
    (window 100, stride 1, window label = any anomalous point, best-F1 threshold, AUC, AP, no point adjustment).
    Explanations of detected windows scored against SMD interpretation labels:
    SHAP (expected gradients), integrated gradients, gradient x input, reconstruction error, random.
    HitRate@100/150, deletion faithfulness, time-step localisation, per-segment detection.
PART = "sens": sensitivity on MACHINES
    window size {50,100,200}, training stride {1,5,10}, SHAP background set (size, draw, selection rule).
"""
import argparse, json, os, platform, random, subprocess, sys, time, urllib.request
from pathlib import Path

# ---- defaults ----
PART = "main"
MACHINES = "machine-1-1"
SMOKE = False
# ---------------------------------------------------------------

p = argparse.ArgumentParser()
p.add_argument("--part", default=PART)
p.add_argument("--machines", default=MACHINES)
p.add_argument("--data", default="data/OmniAnomaly/ServerMachineDataset")
p.add_argument("--out", default="new_results")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--smoke", action="store_true", default=SMOKE)
args = p.parse_args()

try:
    import shap  # noqa
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shap"], check=True)
    import shap  # noqa

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from scipy.stats import kendalltau

OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "machines").mkdir(exist_ok=True); (OUT / "scores").mkdir(exist_ok=True)
DATA = Path(args.data)
STRIDE_TEST, BATCH = 1, 64
EP_MAIN = 1 if args.smoke else 40
EP_BASE = 1 if args.smoke else 20
PER_SEG = 2 if args.smoke else 10
NSAMP = 20 if args.smoke else 200
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG = open(OUT / f"log_{args.part}.txt", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- environment
def environment():
    env = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), numpy=np.__version__, pandas=pd.__version__,
               sklearn=sklearn.__version__, shap=shap.__version__, os=platform.platform())
    try:
        import scipy; env["scipy"] = scipy.__version__
    except Exception:
        pass
    if device.type == "cuda":
        pr = torch.cuda.get_device_properties(0)
        env.update(gpu=pr.name, gpu_mem_gb=round(pr.total_memory / 2**30, 1), n_gpu=torch.cuda.device_count())
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
        env.update(cpu=cpu[0], cpu_threads=len(cpu))
        env["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        pass
    return env


ENV = environment()
log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} part={args.part} smoke={args.smoke}")
log(json.dumps(ENV))
json.dump(ENV, open(OUT / "environment.json", "w"), indent=1)

# ---------------------------------------------------------------- data
log("data folder:", DATA)
BASE_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"


def smd_file(d, m):
    f = DATA / d / f"{m}.txt"
    if f.exists():
        return f
    g = Path("smd_data") / d / f"{m}.txt"
    if not g.exists() or g.stat().st_size == 0:
        g.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{BASE_URL}/{d}/{m}.txt", g)
    return g


def read_smd(path):
    return pd.read_csv(path, header=None).values.astype(np.float32)


def load(m):
    Xtr = read_smd(smd_file("train", m)); Xte = read_smd(smd_file("test", m))
    y = read_smd(smd_file("test_label", m)).reshape(-1).astype(np.int64)
    interp = []
    for line in open(smd_file("interpretation_label", m)):
        line = line.strip()
        if not line:
            continue
        rng_, dims = line.split(":")
        s, e = map(int, rng_.split("-"))
        interp.append((s, e, [int(d) - 1 for d in dims.split(",") if d]))
    if args.smoke:  # small slice around the first labelled segment; numbers are meaningless
        s0 = max(0, interp[0][0] - 1500); e0 = min(len(Xte), s0 + 4000)
        Xtr, Xte, y = Xtr[:2500], Xte[s0:e0], y[s0:e0]
        interp = [(s - s0, min(e, e0 - 1) - s0, d) for s, e, d in interp if s >= s0 and s < e0]
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32), y, interp


def windows(a, W, stride=1):
    idx = np.arange(0, len(a) - W + 1, stride)
    return np.stack([a[i:i + W] for i in idx]).astype(np.float32)


def window_labels(y, W):
    c = np.concatenate([[0], np.cumsum(y)])
    return ((c[W:] - c[:-W]) > 0).astype(np.int64)


def win_max(a, W):
    return np.lib.stride_tricks.sliding_window_view(a, W).max(axis=1)


def to_points(ws, W, n):
    """point score at t = score of the window ending at t (first W-1 points take the first window)."""
    return np.concatenate([np.full(W - 1, ws[0]), ws])[:n]


# ---------------------------------------------------------------- metrics
def best_f1(y, s):
    prec, rec, thr = precision_recall_curve(y, s)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.argmax(f1[:-1])) if len(thr) else 0
    tau = thr[i]
    pred = (s >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); F = 2 * P * R / max(P + R, 1e-12)
    return dict(precision=P, recall=R, f1=F, auc=roc_auc_score(y, s), ap=average_precision_score(y, s),
                accuracy=(tp + tn) / len(y), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(tau)), pred


def evaluate(name, yw, s, y_pt, W, train_s=None):
    r, pred = best_f1(yw, s)
    rp, _ = best_f1(y_pt, to_points(s, W, len(y_pt)))
    r.update({f"pt_{k}": rp[k] for k in ["precision", "recall", "f1", "auc", "ap"]})
    if train_s is not None:
        tau = np.percentile(train_s, 99.9); pp = (s > tau).astype(int)
        tp = int(((pp == 1) & (yw == 1)).sum()); fp = int(((pp == 1) & (yw == 0)).sum()); fn = int(((pp == 0) & (yw == 1)).sum())
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        r.update(pct999_precision=P, pct999_recall=R, pct999_f1=2 * P * R / max(P + R, 1e-12))
    r["method"] = name
    log(f"  [{name}] P={r['precision']*100:.2f} R={r['recall']*100:.2f} F1={r['f1']*100:.2f} AUC={r['auc']*100:.2f} "
        f"AP={r['ap']*100:.2f} | point F1={r['pt_f1']*100:.2f} AUC={r['pt_auc']*100:.2f}")
    return r, pred


# ---------------------------------------------------------------- models
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class XTimeAD(nn.Module):
    def __init__(self, input_dim, window_size=100, d_model=128, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=window_size)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True, activation="gelu")
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.output_layer = nn.Linear(d_model, input_dim)

    def forward(self, x):
        return self.output_layer(self.transformer_encoder(self.positional_encoding(self.input_embedding(x))))


class LSTMAE(nn.Module):
    def __init__(self, m, hidden=64):
        super().__init__()
        self.enc = nn.LSTM(m, hidden, batch_first=True); self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, m)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        y, _ = self.dec(h[-1].unsqueeze(1).repeat(1, x.size(1), 1))
        return self.out(y)


class USAD(nn.Module):
    def __init__(self, n_in, z=100):
        super().__init__()
        h1, h2 = n_in // 2, n_in // 4
        self.enc = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, z), nn.ReLU())
        mk = lambda: nn.Sequential(nn.Linear(z, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, n_in), nn.Sigmoid())
        self.dec1, self.dec2 = mk(), mk()


def train_ae(model, Xw, epochs, lr=1e-4, tag=""):
    set_seed(args.seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(Xw)), batch_size=BATCH, shuffle=True)
    t0 = time.time()
    for ep in range(epochs):
        model.train(); tot = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad(); loss = crit(model(xb), xb); loss.backward(); opt.step()
            tot += loss.item() * xb.size(0)
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"    {tag} epoch {ep+1}/{epochs} loss {tot/len(loader.dataset):.6f} ({time.time()-t0:.0f}s)")
    return model, time.time() - t0


@torch.no_grad()
def ae_scores(model, Xw, per_cell=False):
    model.eval(); out = []
    for i in range(0, len(Xw), 512):
        xb = torch.from_numpy(Xw[i:i + 512]).to(device)
        e = (model(xb) - xb) ** 2
        out.append((e if per_cell else e.mean(dim=(1, 2))).cpu().numpy())
    return np.concatenate(out)


def run_usad(Xtr, Xte, W, M):
    set_seed(args.seed)
    mn, mx = Xtr.min(0), Xtr.max(0)
    mm = lambda a: np.clip((a - mn) / (mx - mn + 1e-8), -5, 5).astype(np.float32)
    Utr = windows(mm(Xtr), W).reshape(-1, W * M); Ute = windows(mm(Xte), W).reshape(-1, W * M)
    usad = USAD(W * M).to(device)
    o1 = torch.optim.Adam(list(usad.enc.parameters()) + list(usad.dec1.parameters()))
    o2 = torch.optim.Adam(list(usad.enc.parameters()) + list(usad.dec2.parameters()))
    ld = DataLoader(TensorDataset(torch.from_numpy(Utr)), batch_size=256, shuffle=True)
    t0 = time.time()
    for ep in range(EP_BASE):
        n = ep + 1
        for (w,) in ld:
            w = w.to(device)
            z = usad.enc(w); w1 = usad.dec1(z); w3 = usad.dec2(usad.enc(w1))
            l1 = (1 / n) * ((w - w1) ** 2).mean() + (1 - 1 / n) * ((w - w3) ** 2).mean()
            o1.zero_grad(); l1.backward(); o1.step()
            z = usad.enc(w); w1 = usad.dec1(z); w2 = usad.dec2(z); w3 = usad.dec2(usad.enc(w1))
            l2 = (1 / n) * ((w - w2) ** 2).mean() - (1 - 1 / n) * ((w - w3) ** 2).mean()
            o2.zero_grad(); l2.backward(); o2.step()
    t = time.time() - t0

    @torch.no_grad()
    def sc(U):
        usad.eval(); out = []
        for i in range(0, len(U), 1024):
            w = torch.from_numpy(U[i:i + 1024]).to(device)
            w1 = usad.dec1(usad.enc(w)); w3 = usad.dec2(usad.enc(w1))
            out.append((0.5 * ((w - w1) ** 2).mean(1) + 0.5 * ((w - w3) ** 2).mean(1)).cpu().numpy())
        return np.concatenate(out)
    return sc(Ute), sc(Utr), t


# ---------------------------------------------------------------- explanations
class ScoreWrapper(nn.Module):
    """window -> anomaly score S(X)."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return ((self.m(x) - x) ** 2).mean(dim=(1, 2)).unsqueeze(1)


def select_windows(pred, interp, n_win, W):
    sel = []
    for k, (s, e, dims) in enumerate(interp):
        c = [t - W + 1 for t in range(s, e + 1) if 0 <= t - W + 1 < n_win]
        c = [w for w in c if pred[w] == 1]
        if c:
            pick = np.unique(np.linspace(0, len(c) - 1, min(PER_SEG, len(c))).round().astype(int))
            sel += [(c[j], k) for j in pick]
    return sel


def shap_phi(score_model, bg, X):
    ex = shap.GradientExplainer(score_model, bg)
    out = []
    for i in range(0, len(X), 25):
        xb = torch.from_numpy(X[i:i + 25]).to(device)
        sv = ex.shap_values(xb, nsamples=NSAMP)
        sv = np.asarray(sv[0] if isinstance(sv, list) else sv)
        out.append(sv.reshape(len(xb), X.shape[1], X.shape[2]))
    return np.concatenate(out)


def grad_attr(score_model, X, ig_steps=0):
    out = []
    for i in range(0, len(X), 25):
        xb = torch.from_numpy(X[i:i + 25]).to(device)
        if ig_steps == 0:
            x = xb.clone().requires_grad_(True)
            g, = torch.autograd.grad(score_model(x).sum(), x); out.append((xb * g).detach().cpu().numpy())
        else:
            tot = torch.zeros_like(xb)
            for a in (torch.arange(ig_steps, dtype=torch.float32) + 0.5) / ig_steps:
                x = (a * xb).clone().requires_grad_(True)
                g, = torch.autograd.grad(score_model(x).sum(), x); tot += g
            out.append((xb * tot / ig_steps).detach().cpu().numpy())
    return np.concatenate(out)


def hitrate(C, sel, interp, pct):
    hs = []
    for c, (_, k) in zip(C, sel):
        gt = set(interp[k][2]); n = int(np.floor(pct / 100 * len(gt)))
        hs.append(len(set(np.argsort(-c)[:n]) & gt) / len(gt))
    return float(np.mean(hs))


def explain(model, Xw_tr, Xw_te, pred, interp, y, W, M, rng, keep_phi=False):
    sel = select_windows(pred, interp, len(Xw_te), W)
    if not sel:
        log("  no detected windows inside labelled segments; explanations skipped")
        return None, None
    idx = np.array([w for w, _ in sel]); X = Xw_te[idx]
    sm = ScoreWrapper(model).eval()
    bg = torch.from_numpy(Xw_tr[rng.choice(len(Xw_tr), 100, replace=False)]).to(device)
    t0 = time.time(); phi = shap_phi(sm, bg, X); t_shap = (time.time() - t0) / len(X)
    t0 = time.time(); ig = grad_attr(sm, X, ig_steps=32); t_ig = (time.time() - t0) / len(X)
    gxi = grad_attr(sm, X)
    err = ae_scores(model, X, per_cell=True)
    Cs = {"SHAP": np.abs(phi).sum(1), "IG": np.abs(ig).sum(1), "GradxInput": np.abs(gxi).sum(1),
          "RecError": err.sum(1), "Random": np.stack([rng.permutation(M) for _ in sel]).astype(float)}
    res = {"n_windows": int(len(idx)), "n_segments": int(len({k for _, k in sel})), "n_segments_total": len(interp),
           "sec_per_window_shap": t_shap, "sec_per_window_ig": t_ig}
    for nm, C in Cs.items():
        res[f"{nm}_hit100"] = hitrate(C, sel, interp, 100); res[f"{nm}_hit150"] = hitrate(C, sel, interp, 150)
    # deletion faithfulness: replace the top-k variables of the window by the same variables of a normal training window
    s0 = ae_scores(model, X)
    ref = Xw_tr[rng.choice(len(Xw_tr), len(idx))]
    for k in [1, 3, 5]:
        for nm, C in Cs.items():
            Xd = X.copy()
            for j in range(len(idx)):
                top = np.argsort(-C[j])[:k]; Xd[j][:, top] = ref[j][:, top]
            res[f"{nm}_del{k}"] = float(np.mean((s0 - ae_scores(model, Xd)) / (s0 + 1e-12)))
    # time-step localisation
    for nm, A in [("SHAP", np.abs(phi).sum(2)), ("RecError", err.sum(2))]:
        si, sp = [], []
        for j, w in enumerate(idx):
            lab = y[w:w + W].astype(bool)
            si.append(A[j][lab].sum() / (A[j].sum() + 1e-12)); sp.append(lab.mean())
        res[f"{nm}_time_share"] = float(np.mean(si)); res["time_share_points"] = float(np.mean(sp))
    log("  expl: " + " ".join(f"{nm}={res[nm+'_hit100']*100:.1f}/{res[nm+'_del3']*100:.1f}" for nm in Cs)
        + "  (HitRate@100 / deletion@3)")
    extra = None
    if keep_phi:
        extra = dict(phi=phi, idx=idx, seg=np.array([k for _, k in sel]), C_err=Cs["RecError"])
    return res, extra


def segments(y):
    d = np.diff(np.concatenate([[0], y, [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def seg_detection(preds, y, W, n_win):
    """per labelled anomaly segment: fraction of windows ending inside it that each method flags."""
    rows = []
    for s, e in segments(y):
        ws = [t - W + 1 for t in range(s, e + 1) if 0 <= t - W + 1 < n_win]
        if not ws:
            continue
        r = dict(start=int(s), end=int(e), length=int(e - s + 1))
        for nm, pr in preds.items():
            r[nm] = float(pr[ws].mean())
        rows.append(r)
    return rows


# ---------------------------------------------------------------- PART main
def run_main(m):
    W = 100
    log(f"### {m}")
    Xtr, Xte, y, interp = load(m); M = Xtr.shape[1]
    Xw_tr, Xw_te, yw = windows(Xtr, W), windows(Xte, W), window_labels(y, W)
    log(f"  train {Xtr.shape} test {Xte.shape} anomalous points {y.sum()} windows {len(Xw_te)} anomalous windows {yw.sum()} segments {len(interp)}")
    R, P, S, T = {}, {}, {}, {}
    set_seed(args.seed)
    model, T["X-TimeAD"] = train_ae(XTimeAD(M, W), Xw_tr, EP_MAIN, tag="xtimead")
    S["X-TimeAD"] = ae_scores(model, Xw_te)
    R["X-TimeAD"], P["X-TimeAD"] = evaluate("X-TimeAD", yw, S["X-TimeAD"], y, W, ae_scores(model, Xw_tr))

    t0 = time.time()
    iso = IsolationForest(n_estimators=100, random_state=args.seed, n_jobs=-1).fit(Xtr)
    S["IF"] = win_max(-iso.score_samples(Xte), W); T["IF"] = time.time() - t0
    R["IF"], P["IF"] = evaluate("Isolation Forest", yw, S["IF"], y, W, win_max(-iso.score_samples(Xtr), W))

    t0 = time.time()
    pca = PCA(n_components=0.95, random_state=args.seed).fit(Xtr)
    rec = lambda a: ((a - pca.inverse_transform(pca.transform(a))) ** 2).mean(axis=1)
    S["PCA"] = win_max(rec(Xte), W); T["PCA"] = time.time() - t0
    R["PCA"], P["PCA"] = evaluate("PCA", yw, S["PCA"], y, W, win_max(rec(Xtr), W))

    set_seed(args.seed)
    lstm, T["LSTM-AE"] = train_ae(LSTMAE(M), Xw_tr, EP_BASE, lr=1e-3, tag="lstm")
    S["LSTM-AE"] = ae_scores(lstm, Xw_te)
    R["LSTM-AE"], P["LSTM-AE"] = evaluate("LSTM-AE", yw, S["LSTM-AE"], y, W, ae_scores(lstm, Xw_tr))
    del lstm

    S["USAD"], s_tr, T["USAD"] = run_usad(Xtr, Xte, W, M)
    R["USAD"], P["USAD"] = evaluate("USAD", yw, S["USAD"], y, W, s_tr)

    rng = np.random.default_rng(args.seed)
    expl, extra = explain(model, Xw_tr, Xw_te, P["X-TimeAD"], interp, y, W, M, rng, keep_phi=(m == "machine-1-1"))
    if extra is not None:
        np.savez_compressed(OUT / f"shap_{m}.npz", y=y, Xte=Xte, interp=np.array([f"{s}-{e}:" + ",".join(map(str, d)) for s, e, d in interp]), **extra)
    out = dict(machine=m, n_train=len(Xtr), n_test=len(Xte), n_anom_points=int(y.sum()), n_windows=len(yw),
               n_anom_windows=int(yw.sum()), detection=R, train_time_s=T, explain=expl,
               segments=seg_detection(P, y, W, len(yw)))
    json.dump(out, open(OUT / "machines" / f"{m}.json", "w"), indent=1, default=float)
    np.savez_compressed(OUT / "scores" / f"{m}.npz", yw=yw, **{k: v.astype(np.float32) for k, v in S.items()})
    del model, Xw_tr, Xw_te
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- PART sens
def run_sens(m):
    log(f"### sensitivity {m}")
    Xtr, Xte, y, interp = load(m); M = Xtr.shape[1]
    out = dict(machine=m, window=[], stride=[], background=[])
    model100 = None
    for W in [50, 100, 200]:
        Xw_tr, Xw_te, yw = windows(Xtr, W), windows(Xte, W), window_labels(y, W)
        set_seed(args.seed)
        mdl, t = train_ae(XTimeAD(M, W), Xw_tr, EP_MAIN, tag=f"W={W}")
        r, pred = evaluate(f"W={W}", yw, ae_scores(mdl, Xw_te), y, W)
        r.update(W=W, train_time_s=t, anom_window_share=float(yw.mean())); out["window"].append(r)
        if W == 100:
            model100, pred100, Xw_tr100, Xw_te100 = mdl, pred, Xw_tr, Xw_te
            out["stride"].append(dict(r, stride=1))
        else:
            del mdl, Xw_tr, Xw_te
    W = 100; yw = window_labels(y, W)
    for st in [5, 10]:
        set_seed(args.seed)
        mdl, t = train_ae(XTimeAD(M, W), Xw_tr100[::st], EP_MAIN, tag=f"stride={st}")
        r, _ = evaluate(f"stride={st}", yw, ae_scores(mdl, Xw_te100), y, W)
        r.update(stride=st, train_time_s=t); out["stride"].append(r); del mdl

    # SHAP background set
    sel = select_windows(pred100, interp, len(Xw_te100), W)
    if sel:
        idx = np.array([w for w, _ in sel]); X = Xw_te100[idx]
        sm = ScoreWrapper(model100).eval()
        n = len(Xw_tr100)
        cfgs = [("random", 100, s) for s in range(5)] + [("random", k, 0) for k in [10, 25, 50, 200]] + [("evenly spaced", 100, 0), ("k-means", 100, 0)]
        ref = None
        for rule, k, s in cfgs:
            rng = np.random.default_rng(s)
            if rule == "random":
                bg = Xw_tr100[rng.choice(n, k, replace=False)]
            elif rule == "evenly spaced":
                bg = Xw_tr100[np.linspace(0, n - 1, k).round().astype(int)]
            else:
                sub = Xw_tr100[rng.choice(n, min(5000, n), replace=False)].reshape(-1, W * M)
                bg = MiniBatchKMeans(k, random_state=s, n_init=3).fit(sub).cluster_centers_.reshape(k, W, M).astype(np.float32)
            t0 = time.time()
            C = np.abs(shap_phi(sm, torch.from_numpy(bg).to(device), X)).sum(1)
            r = dict(rule=rule, size=k, draw=s, hit100=hitrate(C, sel, interp, 100), hit150=hitrate(C, sel, interp, 150),
                     sec=time.time() - t0)
            if ref is None:
                ref = C
            r["kendall_vs_ref"] = float(np.mean([kendalltau(a, b)[0] for a, b in zip(C, ref)]))
            r["top5_overlap_vs_ref"] = float(np.mean([len(set(np.argsort(-a)[:5]) & set(np.argsort(-b)[:5])) / 5 for a, b in zip(C, ref)]))
            log(f"  bg {rule} n={k} draw={s}: HitRate@100={r['hit100']*100:.2f} tau={r['kendall_vs_ref']:.3f} top5={r['top5_overlap_vs_ref']:.2f}")
            out["background"].append(r)
        out["n_explained"] = int(len(idx))
    json.dump(out, open(OUT / f"sens_{m}.json", "w"), indent=1, default=float)
    del model100
    if device.type == "cuda":
        torch.cuda.empty_cache()



# ---------------------------------------------------------------- PART mask: masked reconstruction + variable-normalised score
MASK_RATIO, K_PASS = 0.2, 5


class MaskedXTimeAD(XTimeAD):
    """same encoder; input = [x * (1 - m), m], output = reconstruction of all M variables."""
    def __init__(self, M, W):
        super().__init__(2 * M, W)
        self.output_layer = nn.Linear(self.output_layer.in_features, M)

    def forward(self, x, m):
        return super().forward(torch.cat([x * (1 - m), m], dim=-1))


def train_masked(model, Xw, epochs, tag="masked"):
    set_seed(args.seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xw)), batch_size=BATCH, shuffle=True)
    t0 = time.time()
    for ep in range(epochs):
        model.train(); tot = 0.0
        for (xb,) in loader:
            xb = xb.to(device); m = (torch.rand_like(xb) < MASK_RATIO).float()
            loss = (((model(xb, m) - xb) ** 2) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * xb.size(0)
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"    {tag} epoch {ep+1}/{epochs} loss {tot/len(loader.dataset):.6f} ({time.time()-t0:.0f}s)")
    return model, time.time() - t0


class CellScore(nn.Module):
    """window -> per-cell error (n, T, M), optionally divided by per-variable train error scale.
    masked=True: K_PASS passes over a fixed partition of the cells, each cell scored when it is hidden."""
    def __init__(self, model, W, M, masked, scale=None):
        super().__init__()
        self.m, self.masked = model, masked
        g = torch.from_numpy(np.random.default_rng(0).integers(0, K_PASS, size=(W, M)))
        self.register_buffer("groups", g)
        self.register_buffer("scale", torch.ones(M) if scale is None else torch.as_tensor(scale, dtype=torch.float32))

    def cells(self, x):
        if not self.masked:
            e = (self.m(x) - x) ** 2
        else:
            e = 0
            for k in range(K_PASS):
                mk = (self.groups == k).float().unsqueeze(0).expand_as(x)
                e = e + ((self.m(x, mk) - x) ** 2) * mk
        return e / self.scale

    def forward(self, x):
        return self.cells(x).mean(dim=(1, 2)).unsqueeze(1)


@torch.no_grad()
def cell_errors(cs, Xw, reduce=True):
    cs.eval(); out = []
    for i in range(0, len(Xw), 256):
        e = cs.cells(torch.from_numpy(Xw[i:i + 256]).to(device))
        out.append((e.mean(dim=(1, 2)) if reduce else e).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def var_scale(cs, Xw_tr):
    e = cell_errors(cs, Xw_tr[::10], reduce=False).mean(axis=(0, 1))  # mean train error per variable
    return np.maximum(e, np.median(e))


def explain2(cs, Xw_tr, Xw_te, pred, interp, y, W, M, rng, keep=False, tag=""):
    sel = select_windows(pred, interp, len(Xw_te), W)
    if not sel:
        return None, None
    idx = np.array([w for w, _ in sel]); X = Xw_te[idx]
    cs.eval()
    bg = torch.from_numpy(Xw_tr[rng.choice(len(Xw_tr), 100, replace=False)]).to(device)
    t0 = time.time(); phi = shap_phi(cs, bg, X); t_shap = (time.time() - t0) / len(X)
    ig = grad_attr(cs, X, ig_steps=32); gxi = grad_attr(cs, X)
    err = cell_errors(cs, X, reduce=False)
    Cs = {"SHAP": np.abs(phi).sum(1), "IG": np.abs(ig).sum(1), "GradxInput": np.abs(gxi).sum(1),
          "Error": err.sum(1), "Random": np.stack([rng.permutation(M) for _ in sel]).astype(float)}
    res = {"n_windows": int(len(idx)), "n_segments": int(len({k for _, k in sel})), "n_segments_total": len(interp),
           "sec_per_window_shap": t_shap}
    for nm, C in Cs.items():
        res[f"{nm}_hit100"] = hitrate(C, sel, interp, 100); res[f"{nm}_hit150"] = hitrate(C, sel, interp, 150)
    # deletion: set the top-k variables of the window to their training mean (0 after z-scoring)
    s0 = cell_errors(cs, X)
    for k in [1, 3, 5]:
        for nm, C in Cs.items():
            Xd = X.copy()
            for j in range(len(idx)):
                Xd[j][:, np.argsort(-C[j])[:k]] = 0.0
            drop = (s0 - cell_errors(cs, Xd)) / (s0 + 1e-12)
            res[f"{nm}_del{k}"] = float(np.median(drop)); res[f"{nm}_del{k}_mean"] = float(np.mean(drop))
    si, sp = [], []
    A = np.abs(phi).sum(2)
    for j, w in enumerate(idx):
        lab = y[w:w + W].astype(bool); si.append(A[j][lab].sum() / (A[j].sum() + 1e-12)); sp.append(lab.mean())
    res["SHAP_time_share"] = float(np.mean(si)); res["time_share_points"] = float(np.mean(sp))
    log(f"  expl[{tag}]: " + " ".join(f"{nm}={res[nm+'_hit100']*100:.1f}/{res[nm+'_del3']*100:.1f}" for nm in Cs)
        + "  (HitRate@100 / median deletion@3)")
    extra = dict(phi=phi, idx=idx, seg=np.array([k for _, k in sel])) if keep else None
    return res, extra


def run_mask(m):
    W = 100
    log(f"### {m}")
    Xtr, Xte, y, interp = load(m); M = Xtr.shape[1]
    Xw_tr, Xw_te, yw = windows(Xtr, W), windows(Xte, W), window_labels(y, W)
    R, S, T, E, P = {}, {}, {}, {}, {}
    set_seed(args.seed)
    base, T["base"] = train_ae(XTimeAD(M, W), Xw_tr, EP_MAIN, tag="base")
    set_seed(args.seed)
    msk, T["masked"] = train_masked(MaskedXTimeAD(M, W), Xw_tr, EP_MAIN)
    for nm, mdl, masked in [("base", base, False), ("masked", msk, True)]:
        cs = CellScore(mdl, W, M, masked).to(device)
        S[f"{nm}-raw"] = cell_errors(cs, Xw_te)
        R[f"{nm}-raw"], P[f"{nm}-raw"] = evaluate(f"{nm}-raw", yw, S[f"{nm}-raw"], y, W)
        csn = CellScore(mdl, W, M, masked, var_scale(cs, Xw_tr)).to(device)
        S[f"{nm}-norm"] = cell_errors(csn, Xw_te)
        R[f"{nm}-norm"], P[f"{nm}-norm"] = evaluate(f"{nm}-norm", yw, S[f"{nm}-norm"], y, W)
        if nm == "masked":
            E["masked-norm"], extra = explain2(csn, Xw_tr, Xw_te, P["masked-norm"], interp, y, W, M,
                                               np.random.default_rng(args.seed), keep=(m == "machine-1-1"), tag="masked-norm")
            if extra is not None:
                np.savez_compressed(OUT / f"shapmask_{m}.npz", y=y, interp=np.array([f"{s}-{e}:" + ",".join(map(str, d)) for s, e, d in interp]), **extra)
        else:
            E["base-norm"], _ = explain2(csn, Xw_tr, Xw_te, P["base-norm"], interp, y, W, M, np.random.default_rng(args.seed), tag="base-norm")
    out = dict(machine=m, detection=R, train_time_s=T, explain=E, segments=seg_detection(P, y, W, len(yw)))
    json.dump(out, open(OUT / "machines" / f"{m}.json", "w"), indent=1, default=float)
    np.savez_compressed(OUT / "scores" / f"{m}.npz", yw=yw, **{k: v.astype(np.float32) for k, v in S.items()})
    del base, msk, Xw_tr, Xw_te
    if device.type == "cuda":
        torch.cuda.empty_cache()


machines = args.machines.split(",")
t_all = time.time()
for m in machines:
    t0 = time.time()
    try:
        {"main": run_main, "sens": run_sens, "mask": run_mask}[args.part](m)
    except Exception as e:
        import traceback
        log(f"!!! {m} failed: {e}\n{traceback.format_exc()}")
    log(f"  {m} done in {(time.time()-t0)/60:.1f} min (total {(time.time()-t_all)/60:.1f} min)")
log("ALL DONE")
