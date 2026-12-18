"""
Regeln für die „aktiven" Paper-Bots (17.12.2026): Rotation über mehrere Coins,
Donchian-Ausbruch long/short und Gewinnmitnahme mit Wiedereinstieg.

Anlass: Swing-1 und Swing-3 halten im durchgehenden Trend wochenlang denselben
Short. Diese Regeln handeln von der Bauart her regelmäßig — über Breite (mehr
Coins) und wöchentliches Umschichten statt über schnellere Signale, die an der
Gebühr scheitern. Festlegung und Backtest: docs/BACKTEST_BEFUNDE.md, „Aktive
Strategien". tools/backtest_aktiv.py rechnet mit denselben Funktionen.

Alle Funktionen sehen nur Vergangenes und hängen nur von den Kerzen ab — nach
einem Neustart kommt derselbe Soll-Zustand heraus.
"""
from typing import Optional

import pandas as pd


def rotation_row(returns: pd.Series, n: int, reverse: bool = False,
                 sign_filter: bool = False) -> pd.Series:
    """
    Ein Umschicht-Termin: Coins nach Rendite sortieren; die n stärksten long (+1),
    die n schwächsten short (−1), der Rest 0. `reverse` dreht es um (Schwächste
    long, Stärkste short). `sign_filter`: long nur mit eigener Rendite > 0, short
    nur < 0 — sonst bleibt der Platz leer. Coins ohne Rendite (NaN) zählen nicht;
    gibt es weniger als 2·n Coins, bleibt alles 0.
    """
    out = pd.Series(0, index=returns.index, dtype=int)
    r = returns.dropna()
    if len(r) < 2 * n:
        return out
    # mergesort: bei Gleichstand entscheidet die Reihenfolge der Paar-Liste
    order = r.sort_values(kind='mergesort')
    weak, strong = list(order.index[:n]), list(order.index[-n:])
    longs, shorts = (weak, strong) if reverse else (strong, weak)
    if sign_filter:
        longs = [s for s in longs if r[s] > 0]
        shorts = [s for s in shorts if r[s] < 0]
    out[longs] = 1
    out[shorts] = -1
    return out


def rotation_targets(close: pd.DataFrame, lookback: int, n: int, reverse: bool = False,
                     sign_filter: bool = False, weekday: int = 6) -> pd.DataFrame:
    """
    Soll je Tag und Coin (+1/−1/0) für die wöchentliche Rotation. `close`:
    Tagesschlüsse, eine Spalte je Coin, nach Startdatum der Kerze benannt (UTC).
    Umgeschichtet wird am Schluss der Kerze mit `weekday` (6 = Sonntagskerze,
    schließt Montag 00:00 UTC); bis zum nächsten Termin gilt dasselbe Soll.
    Vor dem ersten Termin: 0.
    """
    ret = close / close.shift(lookback) - 1
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for t in close.index[close.index.weekday == weekday]:
        out.loc[t] = rotation_row(ret.loc[t], n, reverse, sign_filter)
    return out.ffill().fillna(0).astype(int)


def donchian_ls(high: pd.Series, low: pd.Series, close: pd.Series,
                n_in: int, n_out: int) -> pd.Series:
    """
    Donchian long/short: +1 ab Schluss über dem Hoch der vorigen n_in Kerzen, bis
    er unter das Tief der vorigen n_out fällt; −1 spiegelbildlich; sonst 0.
    Hängt vom Weg ab — über die ganze Historie fortgeschrieben.
    (Gleiche Regel wie donchian_ls in tools/backtest_longshort.py.)
    """
    hi_in = high.rolling(n_in).max().shift(1).to_numpy()
    lo_in = low.rolling(n_in).min().shift(1).to_numpy()
    hi_out = high.rolling(n_out).max().shift(1).to_numpy()
    lo_out = low.rolling(n_out).min().shift(1).to_numpy()
    out, p = [], 0
    for i, c in enumerate(close.to_numpy()):
        if p == 1 and c < lo_out[i]:
            p = 0
        elif p == -1 and c > hi_out[i]:
            p = 0
        if p == 0:
            p = 1 if c > hi_in[i] else -1 if c < lo_in[i] else 0
        out.append(p)
    return pd.Series(out, index=close.index)


def take_profit_reentry(base: pd.Series, close: pd.Series, ema: pd.Series,
                        atr: pd.Series, k: float) -> pd.Series:
    """
    Gewinnmitnahme auf einer Trendregel. `base` ist deren Soll (+1/−1/0). Liegt der
    Schlusskurs k × ATR (ATR vom Einstieg) im Gewinn, geht es raus; wieder rein in
    dieselbe Richtung, sobald der Schlusskurs die EMA wieder berührt (long: ≤ EMA,
    short: ≥ EMA). Wechselt `base` die Richtung oder geht auf 0, gilt sofort `base`.
    Hängt vom Weg ab — über die ganze Historie fortgeschrieben.
    """
    b, c, e, a = base.to_numpy(), close.to_numpy(), ema.to_numpy(), atr.to_numpy()
    out, state, entry, entry_atr, waiting = [], 0, 0.0, 0.0, 0
    for i in range(len(c)):
        want = int(b[i])
        if want == 0:
            state, waiting = 0, 0
        elif state == want:
            if (c[i] - entry) * want >= k * entry_atr:
                state, waiting = 0, want
        elif state == 0 and waiting == want:
            if (want == 1 and c[i] <= e[i]) or (want == -1 and c[i] >= e[i]):
                state, entry, entry_atr, waiting = want, c[i], a[i], 0
        else:
            state, entry, entry_atr, waiting = want, c[i], a[i], 0
        out.append(state)
    return pd.Series(out, index=close.index)
