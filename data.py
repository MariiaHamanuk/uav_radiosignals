import io, re, subprocess
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
RAW = HERE / "f4c2b4n755-1" / "DroneRF"
CACHE = HERE / "cache"
Z = r"C:\Program Files\7-Zip\7z.exe"
FS = 40e6
TYPES = {"000": "Background", "100": "Bebop", "101": "AR", "110": "Phantom"}
MODES = {"00": "1 on+connected", "01": "2 hovering", "10": "3 flying", "11": "4 flying+video"}
CACHE.mkdir(exist_ok=True)


def label(df):
    df["drone"] = df.bui.str[0].astype(int)
    df["type"] = df.bui.str[:3].map(TYPES)
    df["mode"] = df.bui.str[3:].map(MODES).where(df.drone == 1, "off")
    return df


def index():
    rows = []
    for a in RAW.rglob("*.rar"):
        for blk in subprocess.run([Z, "l", "-slt", str(a)], capture_output=True, text=True).stdout.split("\n\n"):
            d = dict(re.findall(r"^(\w+) = (.*)$", blk, re.M))
            m = re.search(r"(\d{5})([LH])_(\d+)\.csv$", d.get("Path", ""))
            if m:
                rows.append(dict(archive=str(a), inner=d["Path"], bui=m[1], band=m[2], seg=int(m[3]),
                                 time=pd.to_datetime(d["Modified"][:19]), crc=d["CRC"], size=int(d["Size"])))
    df = label(pd.DataFrame(rows))
    df["sid"] = df.bui + "_" + df.seg.astype(str)
    return df.sort_values(["bui", "seg", "band"]).reset_index(drop=True)


def load(r, keep=True):
    c = CACHE / f"{r.bui}{r.band}_{r.seg}.npy"
    if c.exists():
        return np.load(c).astype(np.float32)
    s = subprocess.run([Z, "e", "-so", r.archive, r.inner], capture_output=True).stdout
    x = pd.read_csv(io.BytesIO(s.replace(b",", b"\n")), header=None, dtype=np.float32)[0].to_numpy()
    if keep:
        np.save(c, x.astype(np.int16) if np.array_equal(x, np.round(x)) and np.abs(x).max() < 32768 else x)
    return x
