import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import signal, stats
from data import index, load, label, FS, HERE

OUT = HERE / "features"
SNRS = ["clean", 20, 10, 5, 0, -5, -10]
W = 20
NPS = 1024
NB = 16
SPURS = [0, 5, 6, 12.5, 15]
f = np.fft.rfftfreq(NPS, 1 / FS)
MASK = np.all(np.abs(f[:, None] - np.array(SPURS)[None] * 1e6) > 60e3, 1)
fm = f[MASK] / 1e6
st = pd.read_csv(HERE / "plots" / "eda" / "file_stats.csv")
P_REF = float(np.median(st[(st.type != "Background") & (st.band == "L")].rms ** 2))
SPEC = ["logpow", "centroid", "bandwidth", "flatness", "entropy", "peak", "rolloff"]
TIME = ["duty", "crest", "kurt", "bursts"]


def temporal(e):
    m = np.median(e); on = e > 4 * m
    return [on.mean(), np.log10(e.max() / m), stats.kurtosis(e), np.count_nonzero(np.diff(on.astype(int)) == 1)]


def segment(item):
    sid, rows = item
    o = OUT / f"{sid}.npz"
    if o.exists():
        return
    x = {r.band: load(r, keep=False) for r in rows.itertuples()}
    rng = np.random.default_rng(int(sid.replace("_", "")))
    res = {}
    for snr in SNRS:
        P, T = [], []
        for b in "LH":
            y = x[b] if snr == "clean" else x[b] + rng.standard_normal(x[b].size, dtype=np.float32) * np.float32(np.sqrt(P_REF / 10 ** (snr / 10)))
            S = signal.spectrogram(y, FS, window="hann", nperseg=NPS, noverlap=NPS // 2)[2]
            fr = np.array_split(np.arange(S.shape[1]), W)
            e = S[MASK].sum(0)
            P.append([S[:, i].mean(1) for i in fr]); T.append([temporal(e[i]) for i in fr])
        res[f"P_{snr}"] = np.array(P, np.float32).transpose(1, 0, 2)
        res[f"T_{snr}"] = np.array(T, np.float32).transpose(1, 0, 2)
    np.savez_compressed(o, **res)
    print(sid, flush=True)


def spectral(P):
    p = P[..., MASK]; tot = p.sum(-1); q = p / tot[..., None]
    c = (q * fm).sum(-1)
    return np.stack([np.log10(tot), c, np.sqrt((q * (fm - c[..., None]) ** 2).sum(-1)),
                     np.exp(np.log(p + 1e-12).mean(-1)) / p.mean(-1), -(q * np.log2(q + 1e-20)).sum(-1) / np.log2(q.shape[-1]),
                     fm[p.argmax(-1)], fm[(np.cumsum(q, -1) < 0.85).sum(-1)]], -1)


def bands(P):
    p = np.where(MASK, P, np.nan)
    return np.log10(np.stack([np.nanmean(c, -1) for c in np.array_split(p, NB, -1)], -1))


def build(snr="clean"):
    meta, P, T = [], [], []
    for s in sorted(OUT.glob("*.npz")):
        z = np.load(s); P.append(z[f"P_{snr}"]); T.append(z[f"T_{snr}"])
        meta += [dict(sid=s.stem, win=w) for w in range(W)]
    P, T, n = np.concatenate(P), np.concatenate(T), len(meta)
    meta = pd.DataFrame(meta); meta["bui"] = meta.sid.str[:5]; meta = label(meta)
    F = dict(bands=bands(P).reshape(n, -1), spec=spectral(P).reshape(n, -1), time=T.reshape(n, -1))
    F["spec+time"] = np.hstack([F["spec"], F["time"]])
    F["all"] = np.hstack([F["bands"], F["spec"], F["time"]])
    names = dict(bands=[f"{b}_band{i}" for b in "LH" for i in range(NB)], spec=[f"{b}_{k}" for b in "LH" for k in SPEC],
                 time=[f"{b}_{k}" for b in "LH" for k in TIME])
    names["spec+time"] = names["spec"] + names["time"]; names["all"] = names["bands"] + names["spec+time"]
    return meta, F, names


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
    df = index()
    keep = df.drop_duplicates("sid").groupby("bui").head(n_per).sid
    items = list(df[df.sid.isin(keep)].groupby("sid"))
    print("segments:", len(items), "P_REF:", P_REF)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p:
        p.map(segment, items, chunksize=1)
