"""
Daytrading-Backtest (04.12.2026): schaffen seltene, große Intraday-Trades die
Fusion-Gebühr (0,25 % je Seite)? Kandidaten, Zeiträume und Kriterium stehen in
docs/BACKTEST_BEFUNDE.md, „Daytrading" — dort VOR dem ersten Lauf festgehalten.

  D1  Volatilitäts-Ausbruch (Tageseröffnung ± k × Vortagesspanne), raus 00:00 UTC
  D2  Gegenbewegung nach ±thr in 1 h, Ziel thr/2 zurück oder 6 h
  D3  US-Start-Ausbruch (erste Stunde ab 9:30 New York, nur Mo–Fr), raus 16:00 New York

Gleiche Simulation wie tools/backtest_swing_opt.py (Signal am Kerzenschluss,
Ausführung nächste Eröffnung, 20 % je Coin, Leihe für Shorts). Jede Regel auch
„nur long" — echt umsetzbar wäre auf Fusion nur das.

Umgebung: SINCE=2023-11-01  CACHE=<Ordner für die 15m-Kerzen>  NEIGHBOURS=1
"""
import importlib.util
import os
import pickle

import numpy as np
import pandas as pd

os.environ.setdefault('SINCE', '2023-11-01')
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
_s = importlib.util.spec_from_file_location('opt', f'{REPO}/tools/backtest_swing_opt.py')
opt = importlib.util.module_from_spec(_s); _s.loader.exec_module(opt)
bl = opt.bl
opt.TF_LEN['15m'] = pd.Timedelta('15min')
BAR = 4                     # 15m-Kerzen je Stunde

PERIODS = [
    ('Prüfung 12/23–11/25', pd.Timestamp('2023-12-01'), pd.Timestamp('2025-12-01')),
    ('Auswahl 12/25–12/26', pd.Timestamp('2025-12-01'), None),
]


def d1_vol_breakout(df, k):
    day = df.index.floor('D')
    g = df.groupby(day)
    day_open = g.o.transform('first')
    rng = (g.h.max() - g.l.min()).shift(1)            # Vortagesspanne
    rng = pd.Series(rng.reindex(day).to_numpy(), index=df.index)
    up, dn = (day_open + k * rng).to_numpy(), (day_open - k * rng).to_numpy()
    c = df.c.to_numpy()
    last_of_day = (df.index + pd.Timedelta('15min')).floor('D') != day   # 23:45-Kerze
    out, s, traded, cur = [], 0, False, None
    for i in range(len(c)):
        if day[i] != cur:
            cur, traded = day[i], False
        if last_of_day[i]:
            s = 0                                     # Ausführung 00:00 → Tagesende
        elif s == 0 and not traded and not np.isnan(up[i]):
            if c[i] > up[i]:
                s, traded = 1, True
            elif c[i] < dn[i]:
                s, traded = -1, True
        out.append(s)
    return pd.Series(out, index=df.index)


def d2_snapback(df, thr, hold_h=6):
    c = df.c.to_numpy()
    r = (df.c / df.c.shift(BAR) - 1).to_numpy()
    out, s, entry, since = [], 0, 0.0, 0
    for i in range(len(c)):
        if s == 1 and (c[i] >= entry * (1 + thr / 2) or i - since >= hold_h * BAR):
            s = 0
        elif s == -1 and (c[i] <= entry * (1 - thr / 2) or i - since >= hold_h * BAR):
            s = 0
        if s == 0 and i > 0:
            if r[i] <= -thr and not r[i - 1] <= -thr:
                s, entry, since = 1, c[i], i
            elif r[i] >= thr and not r[i - 1] >= thr:
                s, entry, since = -1, c[i], i
        out.append(s)
    return pd.Series(out, index=df.index)


def d3_us_open(df):
    ny = df.index.tz_localize('UTC').tz_convert('America/New_York')
    minutes = (ny.hour * 60 + ny.minute).to_numpy()
    date = ny.date
    weekday = (ny.weekday < 5)
    c, h, l = df.c.to_numpy(), df.h.to_numpy(), df.l.to_numpy()
    out, s, cur, hi, lo, traded = [], 0, None, -np.inf, np.inf, False
    for i in range(len(c)):
        if date[i] != cur:
            cur, hi, lo, traded = date[i], -np.inf, np.inf, False
            s = 0
        m = minutes[i]
        if weekday[i] and 570 <= m < 630:              # 9:30–10:30: Spanne bilden
            hi, lo = max(hi, h[i]), min(l[i], lo)
        elif weekday[i] and 630 <= m < 945 and s == 0 and not traded:
            if c[i] > hi:
                s, traded = 1, True
            elif c[i] < lo:
                s, traded = -1, True
        if m >= 945:                                   # 15:45-Kerze → raus 16:00
            s = 0
        out.append(s)
    return pd.Series(out, index=df.index)


def load_15m():
    cache = os.environ.get('CACHE')
    path = os.path.join(cache, f"15m_{os.environ['SINCE']}.pkl") if cache else None
    if path and os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    data = {s: bl.load(s, '15m') for s in bl.SYMBOLS}
    if path:
        pickle.dump(data, open(path, 'wb'))
    return data


def main():
    data = load_15m()
    syms = bl.SYMBOLS
    frames = [data[s] for s in syms]
    rules = {
        'D1 Vol-Ausbruch k 0,5': lambda d, s: d1_vol_breakout(d, 0.5),
        'D2 Gegenbewegung 3 %': lambda d, s: d2_snapback(d, 0.03),
        'D3 US-Start-Ausbruch': lambda d, s: d3_us_open(d),
    }
    if os.environ.get('NEIGHBOURS'):
        rules.update({
            'D1n k 0,3': lambda d, s: d1_vol_breakout(d, 0.3),
            'D1n k 0,8': lambda d, s: d1_vol_breakout(d, 0.8),
            'D2n 2 %': lambda d, s: d2_snapback(d, 0.02),
            'D2n 4 %': lambda d, s: d2_snapback(d, 0.04),
        })
    print("Rendite je Zeitraum bei Gebühr 0,25 % | 0,10 % | 0 % (brutto) · Trades/Monat · größter Einbruch (0,25 %)")
    print("Vergleich Swing-3: Prüfung −19 %, Auswahl +21 %\n")
    for name, fn in rules.items():
        sigs = {s: fn(data[s], s) for s in syms}          # einmal rechnen, dann nur noch nachschlagen
        for label, cut in (('long/short', None), ('nur long', 0)):
            f = (lambda d, s, cut=cut: sigs[s].clip(lower=cut) if cut is not None else sigs[s])
            parts = []
            for p, st, en in PERIODS:
                vals = []
                for fee in (0.0025, 0.0010, 0.0):
                    opt.FEE = fee
                    r, dd, n = opt.simulate(frames, syms, f, '15m', st, en)
                    vals.append(r)
                    if fee == 0.0025:
                        dd25, n25 = dd, n
                parts.append(f"{vals[0]*100:+6.1f} | {vals[1]*100:+6.1f} | {vals[2]*100:+6.1f} %"
                             f" · {n25:4.0f} Tr · DD {dd25*100:4.0f} %")
            print(f"{name:24} {label:10} || " + ' || '.join(parts), flush=True)


if __name__ == '__main__':
    main()
