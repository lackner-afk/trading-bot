"""
Aktive Strategien (17.12.2026): Rotation, Breite und Gewinnmitnahme gegen die
Swing-Bots, die im durchgehenden Trend wochenlang nur einen Short halten.
Kandidaten, Nachbarn, Zeiträume und Kriterien stehen in docs/BACKTEST_BEFUNDE.md,
„Aktive Strategien" — dort VOR dem ersten Lauf festgehalten.

Anders als tools/backtest_swing_opt.py (ein Topf je Coin) rechnet dieses Werkzeug
EIN Depot: jede Position 20 % des aktuellen Kapitals beim Einstieg, höchstens
MAX_POS Positionen, Signal am Kerzenschluss, Ausführung zur nächsten Eröffnung,
Gebühr je Seite, Leihkosten für Shorts, Hebel 1. So wie der Bot es live täte.

Kurse: Binance-USDT-Kerzen vom öffentlichen Datenspiegel (kein Key, keine
Ländersperre). Live rechnet der Bot mit Kraken-EUR.

Umgebung: TAKER_FEE=0.0025  BORROW_DAY=0.0002  NEIGHBOURS=1 (Nachbarwerte rechnen)
          KLINE_CACHE=/pfad (Kerzen als CSV zwischenspeichern)
"""
import os
import sys
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from strategies import daily_trend as dt  # noqa: E402
from strategies import rotation as rot  # noqa: E402

FEE = float(os.environ.get('TAKER_FEE', 0.0025))
BORROW_DAY = float(os.environ.get('BORROW_DAY', 0.0002))
FRAC = 0.2
MAX_POS = 5
SINCE = os.environ.get('SINCE', '2020-06-01')
KLINES = os.environ.get('BINANCE_KLINES', 'https://data-api.binance.vision/api/v3/klines')
CACHE = os.environ.get('KLINE_CACHE')

COINS12 = ['BTC', 'ETH', 'SOL', 'XRP', 'ADA', 'DOGE', 'AVAX', 'TRX', 'DOT', 'LINK', 'LTC', 'BCH']
COINS4 = COINS12[:4]
TF_LEN = {'1h': pd.Timedelta('1h'), '4h': pd.Timedelta('4h'), '1d': pd.Timedelta('1D')}

PERIODS = [
    ('Altdaten 01/21–11/23', pd.Timestamp('2021-01-01'), pd.Timestamp('2023-12-01')),
    ('Prüfung 12/23–11/25', pd.Timestamp('2023-12-01'), pd.Timestamp('2025-12-01')),
    ('Auswahl 12/25–heute', pd.Timestamp('2025-12-01'), None),
    ('seit 24.11.', pd.Timestamp('2026-11-24'), None),
]


# ---------- Daten ----------

def load(coin: str, tf: str) -> pd.DataFrame:
    """Abgeschlossene Kerzen o/h/l/c, nach Startzeit benannt (UTC)."""
    path = os.path.join(CACHE, f'{coin}_{tf}.csv') if CACHE else None
    if path and os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import requests
    since = int(pd.Timestamp(SINCE).timestamp() * 1000)
    rows = []
    while True:
        r = requests.get(KLINES, params={'symbol': f'{coin}USDT', 'interval': tf,
                                         'startTime': since, 'limit': 1000}, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + 1
        if len(batch) < 1000:
            break
    if not rows:
        raise SystemExit(f"Keine Kerzen für {coin} {tf} — Abbruch (keine Zufallskurse).")
    df = pd.DataFrame([r[:5] for r in rows], columns=['ts', 'o', 'h', 'l', 'c']).astype(float)
    df = df.drop_duplicates('ts')
    df.index = pd.to_datetime(df.ts, unit='ms')
    df = df[df.index + TF_LEN[tf] <= pd.Timestamp.now(tz='UTC').tz_convert(None)]   # offene Kerze weg
    df = df[['o', 'h', 'l', 'c']]
    if path:
        os.makedirs(CACHE, exist_ok=True)
        df.to_csv(path)
    return df


def panel(frames: Dict[str, pd.DataFrame], col: str) -> pd.DataFrame:
    return pd.DataFrame({s: d[col] for s, d in frames.items()})


# ---------- Regeln je Coin (nur Vergangenes) ----------

def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df.c.shift(1)
    tr = pd.concat([df.h - df.l, (df.h - prev).abs(), (df.l - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n).mean()


def swing3(d4: pd.DataFrame, d1: pd.DataFrame, band: float = 0.01) -> pd.Series:
    """Swing-3 wie live: 4h EMA 20/50 mit Puffer, nur mit dem Tages-EMA-20/50-Trend."""
    raw = dt.ema_band_direction(d4.c, 20, 50, band)
    day = dt.higher_tf_direction(dt.ema_direction(d1.c, 20, 50), TF_LEN['1d'], d4.index, TF_LEN['4h'])
    return raw.where(raw == day, 0)


def per_coin(frames: Dict[str, pd.DataFrame], fn: Callable) -> pd.DataFrame:
    return pd.DataFrame({s: fn(s, d) for s, d in frames.items()})


# ---------- Depot-Simulation ----------

def simulate(opens: pd.DataFrame, targets: pd.DataFrame, priority: Optional[pd.DataFrame],
             start: pd.Timestamp, end: Optional[pd.Timestamp], bar_days: float,
             max_pos: int = MAX_POS, frac: float = FRAC,
             fee: Optional[float] = None, borrow: Optional[float] = None) -> Tuple[float, float, float, pd.Series]:
    """
    targets.iloc[i] = Soll am Schluss von Kerze i (+1/−1/0), gehandelt zur Eröffnung
    von Kerze i+1. Gehaltene Positionen bleiben, bis ihr Soll wechselt; freie Plätze
    füllt die höchste Priorität zuerst. Rückgabe: Rendite, größter Einbruch,
    Eröffnungen pro Monat, Kapitalkurve.

    Gebucht wie in core/portfolio.py: der Einstieg bindet nur die Positionsgröße,
    die Einstiegsgebühr wird erst beim Schließen abgezogen. Darum passt nach vier
    Positionen zu je 20 % noch eine fünfte ins Guthaben (live am 18.12.2026 so
    beobachtet). Die Kapitalkurve zieht offene Einstiegsgebühren trotzdem sofort ab.
    """
    fee = FEE if fee is None else fee
    borrow = BORROW_DAY if borrow is None else borrow
    syms = list(opens.columns)
    o = opens.to_numpy(dtype=float)
    tg = targets.reindex(columns=syms).fillna(0).to_numpy(dtype=int)
    pr = (priority.reindex(columns=syms).fillna(0).to_numpy(dtype=float)
          if priority is not None else np.zeros_like(o))
    idx = opens.index
    cash, pos, n_open = 1.0, {}, 0          # pos: j → (Seite, Stück, Einstiegswert, Einstiegskurs)
    due = 0.0                               # Einstiegsgebühren offener Positionen (fällig beim Schließen)
    times, curve = [], []
    for i in range(1, len(idx)):
        t = idx[i]
        if t < start or (end is not None and t >= end):
            continue
        px = o[i]
        want = tg[i - 1]
        for j in list(pos):
            side, qty, notional, entry = pos[j]
            if side < 0:
                cash -= notional * borrow * bar_days
            if want[j] != side and not np.isnan(px[j]):
                if side > 0:
                    cash += qty * px[j] * (1 - fee)
                else:
                    cash += notional + qty * (entry - px[j]) - qty * px[j] * fee
                cash -= notional * fee
                due -= notional * fee
                del pos[j]

        def value(j):
            side, qty, notional, entry = pos[j]
            return qty * px[j] if side > 0 else notional + qty * (entry - px[j])

        equity = cash + sum(value(j) for j in pos)
        cands = [j for j in range(len(syms)) if want[j] != 0 and j not in pos and not np.isnan(px[j])]
        cands.sort(key=lambda j: -pr[i - 1][j])
        for j in cands:
            if len(pos) >= max_pos:
                break
            notional = frac * equity
            if notional > cash:
                continue
            cash -= notional
            due += notional * fee
            pos[j] = (int(want[j]), notional / px[j], notional, px[j])
            n_open += 1
        times.append(t)
        curve.append(cash + sum(value(j) for j in pos) - due)
    eq = pd.Series(curve, index=times)
    days = max((eq.index[-1] - eq.index[0]).total_seconds() / 86400, 1)
    return eq.iloc[-1] - 1, (eq / eq.cummax() - 1).min(), n_open / days * 30, eq


def hold(opens: pd.DataFrame, start, end, share: float) -> Tuple[float, float]:
    """Kaufen und liegen lassen: `share` des Kapitals je Coin, eine Kaufgebühr."""
    m = (opens.index >= start) & ((opens.index < end) if end is not None else True)
    p = opens[m]
    eq = (p / p.iloc[0] * share * (1 - FEE)).sum(axis=1) + (1 - share * p.shape[1])
    return eq.iloc[-1] - 1, (eq / eq.cummax() - 1).min()


# ---------- Kandidaten ----------

def build(d1: Dict[str, pd.DataFrame], d4: Dict[str, pd.DataFrame]):
    """→ (Hauptregeln, Nachbarn); je Regel (Zeitrahmen, Coins, Soll, Priorität)."""
    close1 = panel(d1, 'c')
    four = {s: d4[s] for s in COINS4}

    def rotation(lookback, n, reverse=False, sign_filter=False, weekday=6):
        return ('1d', COINS12,
                rot.rotation_targets(close1, lookback, n, reverse=reverse,
                                     sign_filter=sign_filter, weekday=weekday), None)

    def breakout(n_in, n_out):
        tg = per_coin(d1, lambda s, d: rot.donchian_ls(d.h, d.l, d.c, n_in, n_out))
        return ('1d', COINS12, tg, tg * (close1 / close1.shift(28) - 1))

    def swing3_wide(band):
        tg = per_coin(d4, lambda s, d: swing3(d, d1[s], band))
        gap = per_coin(d4, lambda s, d: (d.c.ewm(span=20).mean() / d.c.ewm(span=50).mean() - 1).abs())
        return ('4h', COINS12, tg, gap)

    def take_profit(k):
        tg = per_coin(four, lambda s, d: rot.take_profit_reentry(
            swing3(d, d1[s]), d.c, d.c.ewm(span=20).mean(), atr(d), k))
        return ('4h', COINS4, tg, None)

    rules = {
        'A0 Swing-1 (4h EMA 20/50)': ('4h', COINS4, per_coin(four, lambda s, d: dt.ema_direction(d.c, 20, 50)), None),
        'A7 Swing-3 (Puffer + Tagesfilter)': ('4h', COINS4, per_coin(four, lambda s, d: swing3(d, d1[s])), None),
        'R1 Rotation 28 T, 2 gegen 2': rotation(28, 2),
        'R2 Rotation mit Vorzeichen': rotation(28, 2, sign_filter=True),
        'R3 Gegen-Rotation 7 T': rotation(7, 2, reverse=True),
        'B1 Ausbruch breit (Donchian 20/10)': breakout(20, 10),
        'B2 Swing-3 breit (12 Coins)': swing3_wide(0.01),
        'G1 Swing-3 + Gewinnmitnahme 3 ATR': take_profit(3.0),
    }
    neighbours = {
        'R1n Rückblick 14 T': rotation(14, 2),
        'R1n Rückblick 56 T': rotation(56, 2),
        'R1n 1 gegen 1': rotation(28, 1),
        'R1n 3 gegen 3': rotation(28, 3),
        'R1n donnerstags': rotation(28, 2, weekday=2),
        'R2n Rückblick 14 T': rotation(14, 2, sign_filter=True),
        'R2n Rückblick 56 T': rotation(56, 2, sign_filter=True),
        'R2n 1 gegen 1': rotation(28, 1, sign_filter=True),
        'R2n 3 gegen 3': rotation(28, 3, sign_filter=True),
        'R2n donnerstags': rotation(28, 2, sign_filter=True, weekday=2),
        'R3n Rückblick 3 T': rotation(3, 2, reverse=True),
        'R3n Rückblick 14 T': rotation(14, 2, reverse=True),
        'R3n donnerstags': rotation(7, 2, reverse=True, weekday=2),
        'B1n Kanal 10/5': breakout(10, 5),
        'B1n Kanal 55/20': breakout(55, 20),
        'B2n Puffer 0,5 %': swing3_wide(0.005),
        'B2n Puffer 2 %': swing3_wide(0.02),
        'G1n Gewinnmitnahme 2 ATR': take_profit(2.0),
        'G1n Gewinnmitnahme 4 ATR': take_profit(4.0),
    }
    return rules, neighbours


def main():
    d1 = {s: load(s, '1d') for s in COINS12}
    d4 = {s: load(s, '4h') for s in COINS12}
    opens = {'1d': panel(d1, 'o'), '4h': panel(d4, 'o')}
    rules, neighbours = build(d1, d4)
    todo = dict(rules)
    if os.environ.get('NEIGHBOURS'):
        todo.update(neighbours)
    print(f"Gebühr {FEE:.2%} je Seite · Leihe {BORROW_DAY:.3%}/Tag · {FRAC:.0%} je Position · "
          f"höchstens {MAX_POS} Positionen")
    print("Spalten je Zeitraum: Rendite / größter Einbruch / Eröffnungen pro Monat\n")
    print(f"{'':36} | " + ' | '.join(f"{p:24}" for p, _, _ in PERIODS))
    for name, (tf, coins, targets, priority) in todo.items():
        parts = []
        for _, st, en in PERIODS:
            r, dd, n, _ = simulate(opens[tf][coins], targets, priority, st, en,
                                   TF_LEN[tf] / pd.Timedelta('1D'))
            parts.append(f"{r * 100:+7.1f} % / {dd * 100:4.0f} % / {n:4.1f}")
        print(f"{name:36} | " + ' | '.join(parts), flush=True)
    for label, coins, share in (('Halten 4 Coins je 20 %', COINS4, 0.2),
                                ('Halten 12 Coins je 8,3 %', COINS12, 1 / 12)):
        parts = []
        for _, st, en in PERIODS:
            r, dd = hold(opens['1d'][coins], st, en, share)
            parts.append(f"{r * 100:+7.1f} % / {dd * 100:4.0f} % /    –")
        print(f"{label:36} | " + ' | '.join(parts))


if __name__ == '__main__':
    main()
