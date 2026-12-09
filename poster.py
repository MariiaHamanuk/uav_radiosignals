import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import signal
from sklearn.metrics import balanced_accuracy_score
from data import HERE, FS
from features import OUT as FEAT, MASK, f, P_REF

PL = HERE / "plots" / "poster"
PL.mkdir(parents=True, exist_ok=True)
CREAM, PANEL = "#FFF4E6", (0.14, 0.06, 0.04, 0.62)
CMAP = LinearSegmentedColormap.from_list("ember", ["#1E0C09", "#5A2219", "#B5441F", "#F28C28", "#FFC774", CREAM])
plt.rcParams.update({"font.size": 18, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "text.color": CREAM, "axes.labelcolor": CREAM, "xtick.color": CREAM, "ytick.color": CREAM, "axes.edgecolor": CREAM,
                     "axes.facecolor": PANEL, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.5,
                     "grid.color": CREAM, "grid.alpha": 0.15, "legend.frameon": False, "savefig.facecolor": "none"})
T = {"00000": "Фон", "10000": "Bebop", "10100": "AR Drone", "11000": "Phantom"}
C = dict(zip(T.values(), ["#B39A90", CREAM, "#FFB347", "#FF5E3A"]))
x = lambda bui, b="L", s=0: np.load(HERE / "cache" / f"{bui}{b}_{s}.npy").astype(np.float32)


def save(fig, name):
    fig.tight_layout()
    for e in ["png", "svg"]:
        fig.savefig(PL / f"{name}.{e}", dpi=300)
    plt.close(fig)


fig, ax = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
for a, (bui, t) in zip(ax, T.items()):
    fr, tt, S = signal.spectrogram(x(bui)[: int(0.05 * FS)], FS, nperseg=512, noverlap=256)
    D = 10 * np.log10(S + 1e-12)
    a.pcolormesh(tt * 1e3, fr / 1e6, D, cmap=CMAP, shading="auto", rasterized=True, vmin=np.percentile(D, 5), vmax=np.percentile(D, 99.8))
    a.set_title(t, fontsize=24); a.set_xlabel("час, мс")
    for s in a.spines.values(): s.set_visible(False)
ax[0].set_ylabel("частота, МГц")
save(fig, "01_spectrograms")

fig, ax = plt.subplots(len(T), 1, figsize=(10, 8), sharex=True)
for a, (bui, t) in zip(ax, T.items()):
    z = x(bui); k = int(np.argmax(np.abs(z))); z = z[k - 1200: k + 1200]
    a.plot(np.arange(z.size) / FS * 1e6, z, c=C[t], lw=0.8); a.set_yticks([]); a.spines["left"].set_visible(False)
    a.text(0.01, 0.92, t, transform=a.transAxes, color=C[t], fontsize=22, va="top", bbox=dict(fc=PANEL, ec="none"))
ax[-1].set_xlabel("час, мкс")
save(fig, "02_bursts")

fig, ax = plt.subplots(figsize=(14, 6))
for bui, t in T.items():
    P = np.mean([np.load(s)["P_clean"].mean(0) for s in sorted(FEAT.glob(f"{bui}_*.npz"))], 0)
    for j in range(2):
        ax.plot(f[MASK] / 1e6 + 20 * j, 10 * np.log10(P[j, MASK]), c=C[t], lw=2.5, label=t if j == 0 else None)
ax.axvline(20, c=CREAM, lw=1, ls="--", alpha=0.6)
for xx, s in [(10, "канал L"), (30, "канал H")]: ax.text(xx, 0.97, s, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=20)
ax.set_xticks(range(0, 41, 5), [str(v if v <= 20 else v - 20) for v in range(0, 41, 5)]); ax.set_xlim(0, 40)
ax.set_xlabel("частота, МГц"); ax.set_ylabel("СГП, дБ"); ax.set_ylim(top=ax.get_ylim()[1] + 12)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=20)
save(fig, "03_psd_fingerprints")

z = x("10000")[: int(0.05 * FS)]
fr, tt, S = signal.spectrogram(z, FS, window="hann", nperseg=1024, noverlap=512)
e, tt = S[MASK].sum(0), tt * 1e3
k = (tt >= 12.5) & (tt < 25)
fig = plt.figure(figsize=(16, 9)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
a = fig.add_subplot(gs[0, :])
a.plot(tt, 10 * np.log10(e), c=CREAM, lw=0.8)
for i in range(4):
    a.axvspan(12.5 * i, 12.5 * (i + 1), color="#FFB347" if i == 1 else CREAM, alpha=0.28 if i == 1 else 0.06, lw=0)
    a.text(12.5 * i + 6.25, 1.0, f"вікно {i + 1}", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=16, color="#FFB347" if i == 1 else CREAM)
a.set_xlim(0, 50); a.set_yticks([]); a.set_xlabel("час, мс"); a.set_title("1. Ділимо сигнал на вікна по 12,5 мс", loc="left", pad=34)
a = fig.add_subplot(gs[1, 0])
P = 10 * np.log10(S[:, k].mean(1)); Pm = np.where(MASK, P, np.nan)
a.plot(fr / 1e6, Pm, c="#FFB347", lw=1.2, alpha=0.8)
for j, idx in enumerate(np.array_split(np.arange(fr.size), 16)):
    a.hlines(np.nanmean(Pm[idx]), fr[idx[0]] / 1e6, fr[idx[-1]] / 1e6, color=CREAM, lw=4)
    if j: a.axvline(fr[idx[0]] / 1e6, c=CREAM, lw=0.5, alpha=0.25)
a.set_xlabel("частота, МГц"); a.set_yticks([]); a.set_title("2. Спектр вікна → потужність у 16 смугах", loc="left")
a = fig.add_subplot(gs[1, 1])
ek, tk = e[k], tt[k]; m = np.median(ek); on = ek > 4 * m
a.plot(tk, ek / m, c=CREAM, lw=1); a.axhline(4, c="#FF5E3A", lw=2, ls="--")
a.fill_between(tk, 0, (ek / m).max(), where=on, color="#FF5E3A", alpha=0.3, lw=0)
a.text(0.98, 0.95, f"заповненість {on.mean():.0%}\nімпульсів: {np.count_nonzero(np.diff(on.astype(int)) == 1)}", transform=a.transAxes, ha="right", va="top", fontsize=17)
a.text(tk[0], 4, " поріг", color="#FF5E3A", va="bottom", fontsize=16)
a.set_yscale("log"); a.set_yticks([]); a.minorticks_off(); a.set_xlabel("час, мс"); a.set_title("3. Енергія у часі → імпульси", loc="left")
save(fig, "06_windows")

s = pd.read_csv(HERE / "results" / "summary.csv", dtype={"snr": str}).query("split == 'segment' and fset == 'all'").set_index(["task", "model", "snr"]).bacc_segment
z, rng = x("10100")[: int(0.05 * FS)], np.random.default_rng(0)
fig, ax = plt.subplots(1, 3, figsize=(20, 6.5), sharey=True)
for a, snr, lab in zip(ax, ["clean", "0", "-10"], ["чистий сигнал", "шум = сигнал (0 дБ)", "шум у 10 разів сильніший (−10 дБ)"]):
    y = z if snr == "clean" else z + rng.standard_normal(z.size).astype(np.float32) * np.sqrt(P_REF / 10 ** (int(snr) / 10))
    fr, tt, S = signal.spectrogram(y, FS, nperseg=512, noverlap=256); D = 10 * np.log10(S + 1e-12)
    a.pcolormesh(tt * 1e3, fr / 1e6, D, cmap=CMAP, shading="auto", rasterized=True, vmin=np.percentile(D, 5), vmax=np.percentile(D, 99.8))
    a.set_title(lab, fontsize=19); a.set_xlabel("час, мс")
    a.text(0.5, -0.32, f"тип: {s['type', 'rf', snr]:.0%}   виявлення: {s['detection', 'logreg', snr]:.0%}", transform=a.transAxes, ha="center", va="top", fontsize=24, color="#FFB347")
    for sp in a.spines.values(): sp.set_visible(False)
ax[0].set_ylabel("частота, МГц")
save(fig, "07_noise")

o = pd.read_csv(HERE / "results" / "oof.csv.gz", usecols=["snr", "task", "fset", "model", "split", "y", "pred"], dtype=str)
o = o[(o.fset == "all") & (o.model == "rf") & (o.split == "segment")]
order = ["clean", "20", "10", "5", "0", "-5", "-10"]
fig, ax = plt.subplots(figsize=(10, 6.5))
for task, lab, c in [("detection", "виявлення", CREAM), ("type", "тип", "#FFB347"), ("mode", "режим", "#FF5E3A")]:
    d = o[o.task == task].groupby("snr").apply(lambda g: balanced_accuracy_score(g.y, g.pred), include_groups=False)[order]
    ax.plot(range(len(order)), d, "o-", c=c, lw=4, ms=12, label=lab)
ax.set_xticks(range(len(order)), ["чистий"] + order[1:]); ax.set_xlabel("SNR, дБ"); ax.set_ylabel("точність (balanced)")
ax.set_ylim(0.4, 1.02); ax.grid(axis="y"); ax.legend(loc="lower left", fontsize=20)
save(fig, "04_snr")

print("saved to", PL)
