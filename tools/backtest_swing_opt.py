"""
Swing-Optimierung (04.12.2026): vorab festgelegte Varianten gegen die beiden
Fehlerbilder von Swing-1 (Sägen) und Swing-2 (fallendes Messer).
Varianten, Zeiträume und Kriterien stehen in docs/BACKTEST_BEFUNDE.md,
„Swing-Optimierung" — dort VOR dem ersten Lauf festgehalten.

Wie tools/backtest_longshort.py: Signal am Kerzenschluss, Ausführung zur nächsten
Eröffnung, 20 % je Coin, Hebel 1, Gebühr je Seite. Neu: Positionen dürfen 0
(draußen) sein, Shorts zahlen Leihkosten pro Tag. Basis-Regeln kommen aus
strategies/daily_trend.py (live und Backtest dieselbe Funktion).

Umgebung: TAKER_FEE=0.0025  BORROW_DAY=0.0002  NEIGHBOURS=1 (Nachbarwerte rechnen)
"""
import importlib.util
import os

import numpy as np
import pandas as pd

os.environ.setdefault('SINCE', '2023-08-01')      # Warmlauf vor der Prüfung ab 12/2023
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
_s = importlib.util.spec_from_file_location('bl', f'{REPO}/tools/backtest_longshort.py')
bl = importlib.util.module_from_spec(_s); _s.loader.exec_module(bl)
_s = importlib.util.spec_from_file_location('dt', f'{REPO}/strategies/daily_trend.py')
dt = importlib.util.module_from_spec(_s); _s.loader.exec_module(dt)

FEE = float(os.environ.get('TAKER_FEE', 0.0025))
BORROW_DAY = float(os.environ.get('BORROW_DAY', 0.0002))
FRAC = 0.2
TF_LEN = {'1h': pd.Timedelta('1h'), '4h': pd.Timedelta('4h'), '1d': pd.Timedelta('1D')}

PERIODS = [
    ('Prüfung 12/23–11/25', pd.Timestamp('2023-12-01'), pd.Timestamp('2025-12-01')),
    ('Auswahl 12/25–12/26', pd.Timestamp('2025-12-01'), None),
    ('live ab 24.11.', pd.Timestamp('2026-11-24 21:00'), None),
]


# ---------- Bausteine (nur Vergangenes) ----------

def atr(df, n=14):
    prev = df.c.shift(1)
    tr = pd.concat([df.h - df.l, (df.h - prev).abs(), (df.l - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n).mean()


def higher_tf(sig_hi, tf_hi, idx_lo, tf_lo):
    """Richtung der zuletzt ABGESCHLOSSENEN höheren Kerze — dieselbe Funktion wie live."""
    return dt.higher_tf_direction(sig_hi, TF_LEN[tf_hi], idx_lo, TF_LEN[tf_lo])


def ema_gap(c, fast=20, slow=50):
    a, b = c.ewm(span=fast).mean(), c.ewm(span=slow).mean()
    return a, b


def band_state(gap, width):
    """Dreht erst, wenn gap > width bzw. < -width; dazwischen Richtung halten."""
    out, s = [], 0
    for g, w in zip(gap.to_numpy(), np.broadcast_to(np.asarray(width, dtype=float), gap.shape)):
        if g > w:
            s = 1
        elif g < -w:
            s = -1
        elif s == 0:
            s = 1 if g > 0 else -1
        out.append(s)
    return pd.Series(out, index=gap.index)


def confirm(raw, k):
    """Neue Richtung erst, wenn sie k Kerzen in Folge gilt."""
    out, s = [], 0
    vals = raw.to_numpy()
    for i, v in enumerate(vals):
        if s == 0 or (i >= k - 1 and (vals[i - k + 1:i + 1] == v).all()):
            s = v
        out.append(s)
    return pd.Series(out, index=raw.index)


def cooldown(raw, k):
    """Nach einem Wechsel k Kerzen keine neue Richtung."""
    out, s, last = [], 0, -10**9
    for i, v in enumerate(raw.to_numpy()):
        if v != s and i - last >= k:
            if s != 0:
                last = i
            s = v
        out.append(s)
    return pd.Series(out, index=raw.index)


# ---------- Swing-1-Varianten (4h) ----------

def a_rules(daily):
    """daily: dict symbol → Tages-DataFrame, für A6/A7."""
    def base(d, _):
        return dt.ema_direction(d.c, 20, 50)

    def band_pct(w):
        def f(d, _):
            return dt.ema_band_direction(d.c, 20, 50, w)   # live: Swing-3 (ema_band)
        return f

    def band_atr(k):
        def f(d, _):
            a, b = ema_gap(d.c)
            return band_state((a - b) / atr(d), k)
        return f

    def flat_band(w):
        def f(d, _):
            a, b = ema_gap(d.c)
            g = (a - b) / b
            return pd.Series(np.where(g > w, 1, np.where(g < -w, -1, 0)), index=d.index)
        return f

    def day_filter(inner):
        def f(d, sym):
            raw = inner(d, sym)
            day = dt.ema_direction(daily[sym].c, 20, 50)
            agree = higher_tf(day, '1d', d.index, '4h')
            return raw.where(raw == agree, 0)
        return f

    rules = {
        'A0 Basis 4h EMA 20/50': base,
        'A1 Puffer 1 %': band_pct(0.01),
        'A2 Puffer 0,5 ATR': band_atr(0.5),
        'A3 Bestätigung 2 Kerzen': lambda d, s: confirm(base(d, s), 2),
        'A4 Sperrzeit 24 h': lambda d, s: cooldown(base(d, s), 6),
        'A5 draußen im 1-%-Band': flat_band(0.01),
        'A6 Tagesfilter': day_filter(base),
        'A7 Puffer 1 % + Tagesfilter': day_filter(band_pct(0.01)),
    }
    neighbours = {
        'A1n Puffer 0,5 %': band_pct(0.005),
        'A1n Puffer 2 %': band_pct(0.02),
        'A2n Puffer 0,25 ATR': band_atr(0.25),
        'A2n Puffer 1 ATR': band_atr(1.0),
        'A3n Bestätigung 3 Kerzen': lambda d, s: confirm(base(d, s), 3),
        'A4n Sperrzeit 12 h': lambda d, s: cooldown(base(d, s), 3),
        'A4n Sperrzeit 48 h': lambda d, s: cooldown(base(d, s), 12),
        'A5n draußen im 0,5-%-Band': flat_band(0.005),
        'A5n draußen im 2-%-Band': flat_band(0.02),
        'A7n Puffer 0,5 % + Tagesfilter': day_filter(band_pct(0.005)),
        'A7n Puffer 2 % + Tagesfilter': day_filter(band_pct(0.02)),
    }
    return rules, neighbours


# ---------- Swing-2-Varianten (1h) ----------

def rsi_machine(d, trend=None, exit_mid=False, stop_atr=None, max_hold=None,
                lo=30, hi=70, mid=50):
    """
    Gegen-Swing-RSI mit Zusätzen. Einstieg beim Kreuzen von lo/hi; trend (+1/−1 je
    Kerze) erlaubt nur Einstiege in Trendrichtung, Gegenextrem schließt dann nur.
    """
    r = dt.rsi_wilder(d.c, 14).to_numpy()
    c = d.c.to_numpy()
    a = atr(d).to_numpy() if stop_atr else None
    t = trend.to_numpy() if trend is not None else None
    out, s, entry, since, stop_a = [], 0, 0.0, 0, 0.0
    for i in range(len(c)):
        prev = r[i - 1] if i else np.nan
        cross_lo = r[i] < lo and not prev < lo
        cross_hi = r[i] > hi and not prev > hi
        # Ausstiege
        if s == 1 and (r[i] > hi or (exit_mid and r[i] > mid)):
            s = 0
        elif s == -1 and (r[i] < lo or (exit_mid and r[i] < mid)):
            s = 0
        if s != 0 and stop_atr and (c[i] - entry) * s < -stop_atr * stop_a:
            s = 0
        if s != 0 and max_hold and i - since >= max_hold:
            s = 0
        # Einstiege
        if s == 0:
            want = 1 if cross_lo else -1 if cross_hi else 0
            if want and (t is None or t[i] == want):
                s, entry, since = want, c[i], i
                if stop_atr:
                    stop_a = a[i]
        out.append(s)
    return pd.Series(out, index=d.index)


def b_rules(four):
    def trend(d, sym):
        return higher_tf(dt.ema_direction(four[sym].c, 20, 50), '4h', d.index, '1h')

    rules = {
        'B0 Basis 1h RSI 30/70': lambda d, s: dt.rsi_swing(d.c, 14, 30, 70),
        'B1 Trendfilter 4h EMA': lambda d, s: rsi_machine(d, trend=trend(d, s)),
        'B2 Ziel RSI 50': lambda d, s: rsi_machine(d, exit_mid=True),
        'B3 Stop 2 ATR': lambda d, s: rsi_machine(d, stop_atr=2.0),
        'B4 Zeit-Stopp 48 h': lambda d, s: rsi_machine(d, max_hold=48),
        'B5 Trendfilter + Ziel 50': lambda d, s: rsi_machine(d, trend=trend(d, s), exit_mid=True),
    }
    neighbours = {
        'B2n Ziel RSI 45/55': lambda d, s: _mid(d, 45, 55),
        'B2n Ziel RSI 40/60': lambda d, s: _mid(d, 40, 60),
        'B3n Stop 1 ATR': lambda d, s: rsi_machine(d, stop_atr=1.0),
        'B3n Stop 4 ATR': lambda d, s: rsi_machine(d, stop_atr=4.0),
        'B4n Zeit-Stopp 24 h': lambda d, s: rsi_machine(d, max_hold=24),
        'B4n Zeit-Stopp 96 h': lambda d, s: rsi_machine(d, max_hold=96),
        'B1n Trendfilter 4h EMA 9/21': lambda d, s: rsi_machine(
            d, trend=higher_tf(dt.ema_direction(four[s].c, 9, 21), '4h', d.index, '1h')),
        'B1n Trendfilter Tages-EMA 20/50': lambda d, s: rsi_machine(
            d, trend=higher_tf(dt.ema_direction(_daily[s].c, 20, 50), '1d', d.index, '1h')),
    }
    return rules, neighbours


def _mid(d, lo_mid, hi_mid):
    """B2-Nachbar: long raus über hi_mid, short raus unter lo_mid."""
    r = dt.rsi_wilder(d.c, 14).to_numpy()
    out, s = [], 0
    for i in range(len(r)):
        prev = r[i - 1] if i else np.nan
        if s == 1 and r[i] > hi_mid:
            s = 0
        elif s == -1 and r[i] < lo_mid:
            s = 0
        if s == 0:
            s = 1 if (r[i] < 30 and not prev < 30) else -1 if (r[i] > 70 and not prev > 70) else 0
        out.append(s)
    return pd.Series(out, index=d.index)


# ---------- Simulation ----------

def simulate(frames, symbols, fn, tf, start, end):
    total, trades = None, 0
    per_day = TF_LEN[tf] / pd.Timedelta('1D')
    for sym, df in zip(symbols, frames):
        sig = fn(df, sym)                               # auf voller Historie (Weg-abhängig)
        m = (df.index >= start) & ((df.index < end) if end is not None else True)
        d, sig = df[m], sig[m]
        pos = sig.shift(1).fillna(0)
        ret = d.o.pct_change().shift(-1).fillna(0)
        change = pos.diff().abs().fillna(pos.abs().iloc[0])
        trades += int((change > 0).sum())
        borrow = (pos < 0) * BORROW_DAY * per_day
        eq = (1 + pos * ret - change * FEE - borrow).cumprod()
        total = eq * FRAC if total is None else total + eq * FRAC
    total = total + (1 - FRAC * len(frames))
    days = max((total.index[-1] - total.index[0]).total_seconds() / 86400, 1)
    return total.iloc[-1] - 1, (total / total.cummax() - 1).min(), trades / days * 30


_daily = {}


def main():
    syms = bl.SYMBOLS
    data = {tf: dict(zip(syms, [bl.load(s, tf) for s in syms])) for tf in ('1d', '4h', '1h')}
    _daily.update(data['1d'])
    ra, na = a_rules(data['1d'])
    rb, nb = b_rules(data['4h'])
    groups = [('Swing-1 (4h)', '4h', ra, na), ('Swing-2 (1h)', '1h', rb, nb)]
    hold = lambda d, s: pd.Series(1, index=d.index)
    print(f"Gebühr {FEE:.2%} je Seite · Leihe {BORROW_DAY:.3%}/Tag · 20 % je Coin · {', '.join(syms)}")
    print("Spalten je Zeitraum: Rendite / größter Einbruch / Trades pro Monat\n")
    for title, tf, rules, neigh in groups:
        print(f"== {title}")
        todo = dict(rules)
        todo['   Halten (nur long)'] = hold
        if os.environ.get('NEIGHBOURS'):
            todo.update(neigh)
        frames = [data[tf][s] for s in syms]
        for name, fn in todo.items():
            parts = []
            for p, st, en in PERIODS:
                if p.startswith('live') and tf == '1h':
                    st = pd.Timestamp('2026-11-29 15:00')
                r, dd, n = simulate(frames, syms, fn, tf, st, en)
                parts.append(f"{r * 100:+6.1f} % / {dd * 100:4.0f} % / {n:5.1f}")
            print(f"{name:34} | " + ' | '.join(parts), flush=True)
        print()


if __name__ == '__main__':
    main()
