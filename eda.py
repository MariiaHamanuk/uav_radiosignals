import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import signal, stats
from data import index, load, HERE, FS, TYPES, MODES

OUT = HERE / "plots" / "eda"
ADC = 2 ** 13
N_PER = 3
COL = dict(zip(TYPES.values(), ["tab:gray", "tab:blue", "tab:orange", "tab:green"]))
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=130); plt.close(fig)


df = index()
seg = df.drop_duplicates("sid")
inv = seg.groupby(["type", "bui", "mode"]).size().rename("segments")
print(inv.to_string(), "\ntotal segments:", len(seg), "| files:", len(df))
print("missing L/H pairs:", df.groupby("sid").band.nunique().ne(2).sum())
print("duplicate CRCs:", df[df.crc.duplicated(keep=False)][["sid", "band", "crc"]].to_string() if df.crc.duplicated().any() else "none")
print("implied segment duration: background", 10.25 / 41, "s, drone", 5.25 / 21, "s -> FS =", 1e7 / 0.25 / 1e6, "MS/s if 1e7 samples/part")
inv.to_csv(OUT / "inventory.csv")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
seg.drone.map({0: "no drone", 1: "drone"}).value_counts().plot.bar(ax=ax[0], title="Detection")
seg[seg.drone == 1].type.value_counts().plot.bar(ax=ax[1], title="Drone type")
seg[seg.drone == 1].groupby(["type", "mode"]).size().unstack().plot.bar(ax=ax[2], title="Flight mode per type")
for a in ax: a.set_ylabel("segments")
save(fig, "01_class_balance.png")

fig, ax = plt.subplots(figsize=(14, 4))
for t, g in df[df.band == "L"].groupby("type"):
    ax.scatter(g.time, g.bui, c=COL[t], s=10, label=t)
ax.set_title("File timestamps per code (L band): recording sessions"); ax.legend()
save(fig, "00_timeline.png")

pick = seg.groupby("bui", group_keys=False).apply(lambda g: g.iloc[np.unique(np.linspace(0, len(g) - 1, N_PER).astype(int))])
sub = df[df.sid.isin(pick.sid)]

st = []
for r in sub.itertuples():
    x = load(r)
    st.append(dict(sid=r.sid, bui=r.bui, seg=r.seg, type=r.type, band=r.band, n=x.size, dur_ms=x.size / FS * 1e3,
                   nan=int(np.isnan(x).sum()), integer=bool(np.array_equal(x, np.round(x))), dc=x.mean(), rms=x.std(),
                   peak_dbfs=20 * np.log10(np.abs(x).max() / ADC), rail=np.mean(np.abs(x) >= ADC - 1),
                   lead0=int(np.argmax(x != 0)), kurt=stats.kurtosis(x), nuniq=np.unique(x).size))
st = pd.DataFrame(st)
st.to_csv(OUT / "file_stats.csv", index=False)
print(st.groupby(["type", "band"])[["n", "dur_ms", "nan", "integer", "dc", "rms", "peak_dbfs", "rail", "lead0", "kurt", "nuniq"]].mean().round(3).to_string())

types = [t for t in TYPES.values() if t in set(sub.type)]
drones = [t for t in types if t != "Background"]
one = {t: sub[sub.type == t].sid.iloc[0] for t in types}
get = lambda sid, b: load(next(sub[(sub.sid == sid) & (sub.band == b)].itertuples()))

fig, ax = plt.subplots(len(types), 3, figsize=(16, 2.8 * len(types)))
for i, t in enumerate(types):
    x = get(one[t], "L"); B = 4000
    ax[i, 0].plot(np.arange(x.size // B) * B / FS * 1e3, np.abs(x[: x.size // B * B]).reshape(-1, B).max(1), c=COL[t])
    ax[i, 0].set_title(f"{t} L: envelope (max|x| per 100 us)"); ax[i, 0].set_xlabel("ms")
    k = int(np.argmax(np.abs(x))); z = x[max(k - 1000, 0): k + 1000]
    ax[i, 1].plot(np.arange(z.size) / FS * 1e6, z, c=COL[t]); ax[i, 1].set_title(f"{t} L: 50 us around peak"); ax[i, 1].set_xlabel("us")
    ax[i, 2].hist(x, 300, log=True, color=COL[t]); ax[i, 2].set_title(f"{t} L: amplitude histogram")
save(fig, "02_time_domain.png")

fig, ax = plt.subplots(len(types), 1, figsize=(14, 2.5 * len(types)), sharex=True)
for i, t in enumerate(types):
    for b, o in [("L", 1), ("H", -1)]:
        x = get(one[t], b)[::50]
        ax[i].plot(np.arange(x.size) * 50 / FS * 1e3, x / np.abs(x).max() + o, lw=0.3)
    ax[i].set_title(f"{t} ({one[t]}): L (+1) and H (-1), max-abs normalized"); ax[i].set_yticks([])
ax[-1].set_xlabel("ms")
save(fig, "02b_paper_style.png")

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for j, b in enumerate("LH"):
    for t in types:
        x = get(one[t], b)
        h, e = np.histogram(x / x.std(), 400, range=(-10, 10), density=True)
        ax[j].semilogy(e[:-1], h, c=COL[t], label=t)
    ax[j].semilogy(e[:-1], stats.norm.pdf(e[:-1]), "k--", label="N(0,1)")
    ax[j].set_title(f"Normalized amplitude PDF, band {b}"); ax[j].set_xlabel("x / std"); ax[j].legend()
save(fig, "03_amplitude_pdf.png")

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for j, b in enumerate("LH"):
    d = st[st.band == b]
    ax[j].boxplot([d[d.type == t].rms for t in types], tick_labels=types); ax[j].set_title(f"RMS per segment, band {b}")
for t in types:
    d = st[(st.type == t) & (st.band == "L")]
    ax[2].scatter(d.seg, d.rms, c=COL[t], label=t, s=15)
ax[2].set_title("RMS vs segment index (L): drift check"); ax[2].set_xlabel("segment index"); ax[2].legend()
save(fig, "04_power.png")

f = signal.welch(np.zeros(4096), FS, nperseg=4096)[0] / 1e6
psd = {(r.sid, r.band): signal.welch(load(r), FS, nperseg=4096)[1] for r in sub.itertuples()}
db = lambda p: 10 * np.log10(p + 1e-12)
cls = lambda t, b: np.array([psd[s, b] for s in sub[sub.type == t].sid.unique()])

fig, ax = plt.subplots(1, 2, figsize=(15, 4.5), sharey=True)
for j, b in enumerate("LH"):
    for t in types:
        P = db(cls(t, b))
        ax[j].plot(f, P.mean(0), c=COL[t], label=t); ax[j].fill_between(f, P.min(0), P.max(0), color=COL[t], alpha=0.2)
    ax[j].set_title(f"Welch PSD (mean, min-max over segments), band {b}"); ax[j].set_xlabel("MHz (baseband)"); ax[j].legend()
ax[0].set_ylabel("dB/Hz")
save(fig, "05_psd_types.png")

fig, ax = plt.subplots(figsize=(15, 4.5))
for t in types:
    ax.plot(np.r_[f, f + f[-1]], db(np.r_[cls(t, "L").mean(0), cls(t, "H").mean(0)]), c=COL[t], label=t)
ax.axvline(f[-1], c="k", ls="--"); ax.set_xlabel("L bins | H bins (MHz baseband, concatenated)"); ax.set_ylabel("dB/Hz")
ax.set_title("Concatenated L|H mean PSD (check level jump at the boundary)"); ax.legend()
save(fig, "05b_psd_concat.png")

fig, ax = plt.subplots(len(drones), 2, figsize=(15, 3.5 * len(drones)), sharey=True, squeeze=False)
for i, t in enumerate(drones):
    for j, b in enumerate("LH"):
        for bui in sorted(sub[sub.type == t].bui.unique()):
            ax[i, j].plot(f, db(np.mean([psd[s, b] for s in sub[sub.bui == bui].sid.unique()], 0)), label=MODES[bui[3:]])
        ax[i, j].set_title(f"{t}: PSD per flight mode, band {b}"); ax[i, j].set_xlabel("MHz (baseband)"); ax[i, j].legend()
save(fig, "06_psd_modes.png")

fig, ax = plt.subplots(len(types), 2, figsize=(15, 3 * len(types)))
for i, t in enumerate(types):
    for j, b in enumerate("LH"):
        fs_, tt, S = signal.spectrogram(get(one[t], b), FS, nperseg=1024, noverlap=0)
        ax[i, j].pcolormesh(tt * 1e3, fs_ / 1e6, db(S), shading="auto", rasterized=True)
        ax[i, j].set_title(f"{t} {b} ({one[t]})"); ax[i, j].set_xlabel("ms"); ax[i, j].set_ylabel("MHz")
save(fig, "07_spectrograms.png")

snr = []
fig, ax = plt.subplots(1, 2, figsize=(15, 4), sharey=True)
for j, b in enumerate("LH"):
    bg = cls("Background", b).mean(0)
    for t in drones:
        ax[j].plot(f, db(cls(t, b).mean(0) / bg), c=COL[t], label=t)
        snr += [dict(type=t, band=b, sid=s, ratio_db=db(psd[s, b].sum() / bg.sum())) for s in sub[sub.type == t].sid.unique()]
    ax[j].axhline(0, c="k", lw=0.5); ax[j].set_title(f"PSD ratio drone / background, band {b}"); ax[j].set_xlabel("MHz (baseband)"); ax[j].legend()
ax[0].set_ylabel("dB")
save(fig, "08_snr.png")
snr = pd.DataFrame(snr); snr.to_csv(OUT / "power_ratio.csv", index=False)
print(snr.groupby(["type", "band"]).ratio_db.describe().round(2).to_string())

fig, ax = plt.subplots(len(types), 2, figsize=(15, 3 * len(types)), sharey=True)
for i, t in enumerate(types):
    for j, b in enumerate("LH"):
        x = get(one[t], b)
        P = np.array([signal.welch(c, FS, nperseg=4096)[1] for c in np.array_split(x, 20)])
        ax[i, j].plot(f, db(P).T, lw=0.5, alpha=0.6); ax[i, j].plot(f, db(P.mean(0)), "k", lw=1.5)
        ax[i, j].set_title(f"{t} {b}: PSD of 20 sub-windows ({db(P).std(0).mean():.1f} dB mean spread)")
save(fig, "09_stationarity.png")

fig, ax = plt.subplots(1, len(types), figsize=(4 * len(types), 3.5), sharey=True)
B, lags = 4000, np.arange(-50, 51)
for i, t in enumerate(types):
    e = [np.sqrt((get(one[t], b)[: 10 ** 7 // B * B].reshape(-1, B) ** 2).mean(1)) for b in "LH"]
    e = [(v - v.mean()) / v.std() for v in e]
    c = signal.correlate(e[0], e[1], "full") / e[0].size; m = c.size // 2
    ax[i].plot(lags * B / FS * 1e3, c[m - 50: m + 51], c=COL[t]); ax[i].set_title(f"{t}: L-H envelope xcorr"); ax[i].set_xlabel("lag, ms")
save(fig, "10_lh_xcorr.png")
print("saved to", OUT)
