import datetime as dt
import numpy as np
import pandas as pd

NAMES = ["Роторное бурение", "Слайдирование", "Проработка с вращением", "Промывка без вращения",
         "Подъём инструмента", "Спуск инструмента", "Инструмент в клиньях",
         "Перемещения без циркуляции", "Простой на весу"]

P = dict(flow=1.0, press=2.0, rpm=5.0,
         slips=0.85,
         depth_step=0.05,
         trip_min=20,
         trip_delta=50.0,
         speed=0.01,
         win=1.0,
         min_sec=60)
COLS = ["Depth", "HL", "TravelingBlockPosition", "BitPosition"]

def restore(col):
    is_date = col.map(lambda x: isinstance(x, dt.datetime))
    num = pd.to_numeric(col.mask(is_date), errors="coerce")
    near = num.interpolate(limit_direction="both")
    for i in col.index[is_date]:
        d = col[i]
        options = float(f"{d.year}.{d.month}"), float(f"{d.month}.{d.year}")
        num[i] = min(options, key=lambda v: abs(v - near[i]))
    return num

def load(path="hakhathon_data.xlsx"):
    df = pd.read_excel(path)
    for c in COLS:
        df[c] = restore(df[c])
    assert df[COLS].notna().all().all()
    return df

def time_blocks(df):
    return (df.Time.diff().dt.total_seconds() > 60).cumsum()

def classify(df, p=P):
    block = time_blocks(df)
    def roll(s, sec, f):
        window = f"{int(sec * p['win'])}s"
        out = pd.Series(index=s.index, dtype=float)
        for _, idx in s.groupby(block).groups.items():
            part = pd.Series(s[idx].astype(float).values, index=df.Time[idx])
            out[idx] = getattr(part.rolling(window, center=True, min_periods=1), f)().values
        return out

    pump = roll((df.InletFlow > p["flow"]) | (df.ManifoldPressure > p["press"]), 25, "median") > 0.5
    rot = roll(df.Turn_rotor.clip(lower=0), 25, "median") > p["rpm"]
    slips = roll(df.WedgePosition, 15, "median") < p["slips"]
    deeper = (roll(df.Depth, 120, "max") - roll(df.Depth, 120, "min")) > p["depth_step"]
    step = df.TravelingBlockPosition.groupby(block).diff().abs().fillna(0)
    sec = df.Time.groupby(block).diff().dt.total_seconds().fillna(0)
    moving = roll(step, 60, "sum") > p["speed"] * roll(sec, 60, "sum")

    trend = np.zeros(len(df))
    half = np.timedelta64(int(p["trip_min"] * p["win"] * 30), "s")
    for _, idx in df.groupby(block).groups.items():
        t, x = df.Time[idx].values, df.BitPosition[idx].values
        lo = np.searchsorted(t, t - half)
        hi = np.searchsorted(t, t + half, side="right") - 1
        trend[idx] = x[hi] - x[lo]

    drill = deeper & pump & ~slips

    up = (trend > p["trip_delta"]) & ~pump
    down = (trend < -p["trip_delta"]) & ~pump
    conds = [drill & rot, drill & ~rot, up, down, slips, pump & rot, pump, moving]
    return np.select(conds, [0, 1, 4, 5, 6, 2, 3, 7], default=8)

def merge_short(df, y, min_sec=P["min_sec"]):
    """Сегменты короче min_sec отдаём более длинному соседу, начиная с самых коротких."""
    y = y.copy()
    sec = df.Time.diff().dt.total_seconds().clip(upper=10).fillna(5).values
    for _, idx in df.groupby(time_blocks(df)).groups.items():
        idx = np.asarray(idx)
        while True:
            starts = np.r_[0, np.flatnonzero(np.diff(y[idx])) + 1]
            length = np.add.reduceat(sec[idx], starts)
            if len(starts) == 1 or length.min() >= min_sec:
                break
            ends = np.r_[starts[1:], len(idx)]
            done = -2
            for i in np.flatnonzero(length < min_sec):
                if i == done + 1:
                    continue
                left = length[i-1] if i > 0 else -1
                right = length[i+1] if i + 1 < len(starts) else -1
                j = i - 1 if left >= right else i + 1
                y[idx[starts[i]:ends[i]]] = y[idx[starts[j]]]
                done = i
    return y

def main():
    df = load()
    y = merge_short(df, classify(df))
    assert len(np.unique(y)) == 9
    pd.DataFrame({"ID": df.ID, "class": y}).to_csv("submission.csv", index=False)
    print(pd.Series(y).value_counts().sort_index().rename(lambda i: NAMES[i]))

if __name__ == "__main__":
    main()
