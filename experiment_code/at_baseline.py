"""
Anomaly Transformer baseline (Xu et al., ICLR 2022) under the X-TimeAD protocol.

Model, minimax association-discrepancy loss and anomaly criterion follow the official code
(github.com/thuml/Anomaly-Transformer, MIT licence) with its SMD settings: d_model 512, 8 heads,
3 layers, d_ff 512, k = 3, temperature 50, Adam lr 1e-4 halved every epoch, batch 256, 10 epochs.
Changes needed for a fair, leakage-free comparison (stated in the paper):
  * one model per machine, trained on stride-1 windows of the training half (as every other method);
  * fixed 10 epochs; the official early stopping, which monitors the TEST loader, is not used;
  * point scores from non-overlapping windows (official 'thre' loader), plus one extra window that
    covers the tail; window score = max point score inside the window (as for PCA / Isolation Forest);
  * label-free threshold = 99.9th percentile of training window scores (same rule as all methods).
Data loading, windows, labels, metrics and per-segment detection are copied verbatim from xtimead.py.
"""
import argparse, json, math, os, platform, random, sys, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix

p = argparse.ArgumentParser()
p.add_argument("--machines", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

OUT = Path(args.out); (OUT / "machines").mkdir(parents=True, exist_ok=True); (OUT / "scores").mkdir(exist_ok=True)
DATA = Path(args.data)
BASE_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG = open(OUT / "log_at.txt", "a")
W, BATCH, LR, K, TEMP = 100, 256, 1e-4, 3, 50
EPOCHS = 1 if args.smoke else 10
D_MODEL = 64 if args.smoke else 512
D_FF = 64 if args.smoke else 512

# ================================================================ shared protocol (verbatim from xtimead.py)
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)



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


# ================================================================ official Anomaly Transformer model
class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term); pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.tokenConv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1, padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.tokenConv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.0):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model); self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class AnomalyAttention(nn.Module):
    def __init__(self, win_size, attention_dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(attention_dropout)
        idx = torch.arange(win_size).float()
        self.register_buffer("distances", (idx[:, None] - idx[None, :]).abs())  # official: .cuda() tensor

    def forward(self, queries, keys, values, sigma):
        B, L, H, E = queries.shape
        scale = 1.0 / math.sqrt(E)
        attn = scale * torch.einsum("blhe,bshe->bhls", queries, keys)
        sigma = sigma.transpose(1, 2)
        window_size = attn.shape[-1]
        sigma = torch.sigmoid(sigma * 5) + 1e-5
        sigma = torch.pow(3, sigma) - 1
        sigma = sigma.unsqueeze(-1).repeat(1, 1, 1, window_size)
        prior = self.distances.unsqueeze(0).unsqueeze(0).repeat(sigma.shape[0], sigma.shape[1], 1, 1)
        prior = 1.0 / (math.sqrt(2 * math.pi) * sigma) * torch.exp(-prior ** 2 / 2 / (sigma ** 2))
        series = self.dropout(torch.softmax(attn, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", series, values)
        return V.contiguous(), series, prior, sigma


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        dk = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, dk * n_heads); self.key_projection = nn.Linear(d_model, dk * n_heads)
        self.value_projection = nn.Linear(d_model, dk * n_heads); self.sigma_projection = nn.Linear(d_model, n_heads)
        self.out_projection = nn.Linear(dk * n_heads, d_model); self.n_heads = n_heads

    def forward(self, x):
        B, L, _ = x.shape; H = self.n_heads
        q = self.query_projection(x).view(B, L, H, -1); k = self.key_projection(x).view(B, L, H, -1)
        v = self.value_projection(x).view(B, L, H, -1); sigma = self.sigma_projection(x).view(B, L, H)
        out, series, prior, sigma = self.inner_attention(q, k, v, sigma)
        return self.out_projection(out.view(B, L, -1)), series, prior, sigma


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout=0.0, activation="gelu"):
        super().__init__()
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1); self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model); self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout); self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        new_x, attn, mask, sigma = self.attention(x)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn, mask, sigma


class AnomalyTransformer(nn.Module):
    def __init__(self, win_size, enc_in, c_out, d_model=512, n_heads=8, e_layers=3, d_ff=512, dropout=0.0):
        super().__init__()
        self.embedding = DataEmbedding(enc_in, d_model, dropout)
        self.layers = nn.ModuleList([EncoderLayer(AttentionLayer(AnomalyAttention(win_size, dropout), d_model, n_heads),
                                                  d_model, d_ff, dropout=dropout) for _ in range(e_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x):
        h = self.embedding(x); series_l, prior_l = [], []
        for layer in self.layers:
            h, s, pr, _ = layer(h); series_l.append(s); prior_l.append(pr)
        return self.projection(self.norm(h)), series_l, prior_l


def my_kl_loss(p, q):  # official
    res = p * (torch.log(p + 0.0001) - torch.log(q + 0.0001))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


def norm_prior(pr):
    return pr / torch.unsqueeze(torch.sum(pr, dim=-1), dim=-1).repeat(1, 1, 1, W)


# ================================================================ training and scoring
def train_at(Xw):
    set_seed(args.seed)
    model = AnomalyTransformer(W, Xw.shape[2], Xw.shape[2], d_model=D_MODEL, d_ff=D_FF).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR); mse = nn.MSELoss()
    g = torch.Generator(); g.manual_seed(args.seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xw)), batch_size=BATCH, shuffle=True, generator=g)
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train(); tot = []
        for (xb,) in loader:
            xb = xb.to(device); opt.zero_grad()
            out, series, prior = model(xb)
            s_loss, p_loss = 0.0, 0.0
            for u in range(len(prior)):
                pn = norm_prior(prior[u])
                s_loss += torch.mean(my_kl_loss(series[u], pn.detach())) + torch.mean(my_kl_loss(pn.detach(), series[u]))
                p_loss += torch.mean(my_kl_loss(pn, series[u].detach())) + torch.mean(my_kl_loss(series[u].detach(), pn))
            s_loss, p_loss = s_loss / len(prior), p_loss / len(prior)
            rec = mse(out, xb)
            loss1, loss2 = rec - K * s_loss, rec + K * p_loss
            loss1.backward(retain_graph=True); loss2.backward(); opt.step()  # official minimax
            tot.append(loss1.item())
        for gr in opt.param_groups:  # official adjust_learning_rate(opt, epoch+1, lr): lr * 0.5 ** ((epoch+1-1)//1)
            gr["lr"] = LR * (0.5 ** ep)
        log(f"    at epoch {ep+1}/{EPOCHS} loss1 {np.mean(tot):.6f} ({time.time()-t0:.0f}s)")
    return model, time.time() - t0


@torch.no_grad()
def point_scores(model, a):
    """official criterion per time step: softmax(-(series+prior) KL * T) * per-step MSE, from non-overlapping windows."""
    model.eval(); n = len(a)
    starts = list(range(0, n - W + 1, W))
    if starts[-1] + W < n:
        starts.append(n - W)  # tail window; only its uncovered points are used
    out = np.zeros(n, dtype=np.float64); filled = np.zeros(n, dtype=bool)
    for i in range(0, len(starts), BATCH):
        st = starts[i:i + BATCH]
        xb = torch.from_numpy(np.stack([a[s:s + W] for s in st]).astype(np.float32)).to(device)
        o, series, prior = model(xb)
        loss = torch.mean((xb - o) ** 2, dim=-1)
        s_loss, p_loss = 0.0, 0.0
        for u in range(len(prior)):
            pn = norm_prior(prior[u])
            s_loss = s_loss + my_kl_loss(series[u], pn.detach()) * TEMP
            p_loss = p_loss + my_kl_loss(pn, series[u].detach()) * TEMP
        cri = (torch.softmax(-s_loss - p_loss, dim=-1) * loss).cpu().numpy()
        for s, c in zip(st, cri):
            m = ~filled[s:s + W]; out[s:s + W][m] = c[m]; filled[s:s + W] |= m
    assert filled.all()
    return out


def run(m):
    log(f"### {m} seed {args.seed}")
    Xtr, Xte, y, interp = load(m)
    yw = window_labels(y, W)
    model, t = train_at(windows(Xtr, W))
    s_te, s_tr = win_max(point_scores(model, Xte), W), win_max(point_scores(model, Xtr), W)
    r, pred = evaluate("AnomalyTransformer", yw, s_te, y, W, s_tr)
    out = dict(machine=m, seed=args.seed, n_test=len(Xte), n_windows=len(yw), detection={"AnomalyTransformer": r},
               train_time_s={"AnomalyTransformer": t}, segments=seg_detection({"AnomalyTransformer": pred}, y, W, len(yw)))
    json.dump(out, open(OUT / "machines" / f"{m}.json", "w"), indent=1, default=float)
    np.savez_compressed(OUT / "scores" / f"{m}.npz", yw=yw, AnomalyTransformer=s_te.astype(np.float32))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


env = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
           sklearn=sklearn.__version__, gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
json.dump(env, open(OUT / "environment.json", "w"), indent=1)
log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} AnomalyTransformer seed={args.seed} smoke={args.smoke} {json.dumps(env)}")
t_all = time.time()
for m in args.machines.split(","):
    t0 = time.time()
    try:
        run(m)
    except Exception as e:
        import traceback
        log(f"!!! {m} failed: {e}\n{traceback.format_exc()}")
    log(f"  {m} done in {(time.time()-t0)/60:.1f} min (total {(time.time()-t_all)/60:.1f} min)")
log("ALL DONE")
