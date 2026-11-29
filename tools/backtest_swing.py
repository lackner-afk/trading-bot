"""
Swing-Backtest (29.11.2026): fangen schnellere Regeln die kleinen Swings, die
Swing-1 (EMA 20/50 auf 4h) aussitzt? Grundlage für Swing-2.

Acht Regeln VORAB festgelegt, alle berichtet. Gleiche Simulation wie
tools/backtest_longshort.py (20 % je Coin, Hebel 1, Ausführung nächste Eröffnung,
keine Leihkosten). Die RSI-Regel kommt aus strategies/daily_trend.py — live und
im Backtest dieselbe Funktion.

Umgebung: TAKER_FEE=0.0025  SINCE=2025-09-01 (Warmlauf für 365 Tage)
"""
import importlib.util
import os

import pandas as pd

os.environ.setdefault('SINCE', '2025-09-01')   # vor dem Laden von backtest_longshort
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
spec = importlib.util.spec_from_file_location('bl', f'{REPO}/tools/backtest_longshort.py')
bl = importlib.util.module_from_spec(spec); spec.loader.exec_module(bl)
ema = bl.ema_direction

_spec2 = importlib.util.spec_from_file_location('dt', f'{REPO}/strategies/daily_trend.py')
dt = importlib.util.module_from_spec(_spec2); _spec2.loader.exec_module(dt)


def rsi_swing(df, n=14, lo=30, hi=70):
    return dt.rsi_swing(df.c, n, lo, hi)


def zz_follow(df, thr):
    """Zickzack-Folger: dreht, sobald der Kurs thr vom letzten Extrem zurückläuft (ohne Zukunftsblick)."""
    out, p, ext = [], 0, df.c.iloc[0]
    for x in df.c:
        if p >= 0: ext = max(ext, x) if p == 1 else ext
        if p == 1 and x < ext*(1-thr): p, ext = -1, x
        elif p == -1:
            ext = min(ext, x)
            if x > ext*(1+thr): p, ext = 1, x
        elif p == 0:
            p, ext = 1, x
        out.append(p)
    return pd.Series(out, index=df.index)

V = {
 'live: 4h EMA 20/50':        ('4h', lambda d: ema(d.c, 20, 50)),
 '4h EMA 9/21':               ('4h', lambda d: ema(d.c, 9, 21)),
 '4h EMA 5/13':               ('4h', lambda d: ema(d.c, 5, 13)),
 '1h EMA 9/21':               ('1h', lambda d: ema(d.c, 9, 21)),
 '4h RSI14 30/70 (Gegenswing)':('4h', lambda d: rsi_swing(d, 14, 30, 70)),
 '1h RSI14 30/70 (Gegenswing)':('1h', lambda d: rsi_swing(d, 14, 30, 70)),
 '1h Zickzack-Folger 3 %':    ('1h', lambda d: zz_follow(d, 0.03)),
 '1h Zickzack-Folger 5 %':    ('1h', lambda d: zz_follow(d, 0.05)),
}
data = {tf: [bl.load(s, tf) for s in bl.SYMBOLS] for tf in ('4h', '1h')}
now = data['1h'][0].index[-1]
per = [('seit 24.11.', pd.Timestamp('2026-11-24 22:00')), ('90 T', now-pd.Timedelta(days=90)), ('365 T', now-pd.Timedelta(days=365))]
print(f"Gebühr {bl.FEE:.2%} je Seite · 20 % je Coin · Rendite aufs Gesamtkapital")
for name,(tf,fn) in V.items():
    parts=[]
    for p, st in per:
        r, dd, n = bl.simulate(data[tf], fn, st)
        parts.append(f"{p}: {r*100:+6.1f} % (DD {dd*100:4.0f} %, {n:4.0f} Tr/Mon)")
    print(f"{name:30} | " + ' | '.join(parts), flush=True)
