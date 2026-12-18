"""
Tages-Trendfilter (Test T1, docs/BACKTEST_BEFUNDE.md): eine Coin halten, solange
mindestens 3 von 5 einfachen Trendregeln auf abgeschlossenen Tageskerzen
Aufwärtstrend sagen — sonst draußen bleiben.

Regeln (vorab festgelegt, nicht optimiert):
  sma50 / sma100 / sma200   Schlusskurs über dem gleitenden Durchschnitt
  mom30 / mom90             Schlusskurs höher als vor 30 / 90 Tagen

Der Wert liegt im Crash-Schutz, nicht im Timing: 2022 verlor Halten 65–76 %,
die Mehrheitsregel 21–37 %. Keine Einzelregel war überall die beste, darum die
Mehrheit. tools/backtest_daily.py rechnet mit denselben Funktionen.

Zweite Regel (`rule: donchian`, Panda-9 seit 28.10.2026): Donchian-Ausbruch —
Kauf über dem 20-Tage-Hoch, Verkauf unter dem 10-Tage-Tief. Gleicher Ablauf,
nur eine andere Trendfamilie, damit beide Paper-Bots Verschiedenes testen.

Dritte Regel (`rule: ema`, Swing-1 seit 24.11.2026): EMA 20/50 auf 4h-Kerzen,
immer im Markt — long, solange die schnelle EMA über der langsamen liegt, sonst
short. Nur für einen Paper-Bot mit `exchange_rules.spot_only: false`: Fusion
kann nicht shorten, der Bot tut nur so. Begründung und Backtest:
docs/BACKTEST_BEFUNDE.md, „Long/Short auf 4h-Kerzen".

Vierte Regel (`rule: rsi`, Swing-2 seit 29.11.2026): RSI 14 auf 1h-Kerzen, gegen
den Swing — long, sobald der RSI unter 30 fällt, short, sobald er über 70 steigt,
dazwischen die Richtung halten (vor dem ersten Extrem: draußen). Soll kleine
Swings mitnehmen statt Trends zu folgen. Ebenfalls nur Paper mit Shorts; Backtest
(beste von acht vorab festgelegten Regeln — Vorsicht, Auswahl im Nachhinein):
docs/BACKTEST_BEFUNDE.md, „Swing-2".

Zusätze zur EMA-Regel (Swing-3 seit 04.12.2026, `config/ema_4h_filter.yaml`):
`ema_band` — dreht erst, wenn die EMAs um mehr als diesen Anteil auseinanderliegen,
dazwischen Richtung halten (gegen das Hin-und-her an der Kreuzung);
`trend_timeframe` — handelt nur, wenn die EMA 20/50 auf diesem größeren Zeitrahmen
in dieselbe Richtung zeigt, sonst draußen. Backtest: docs/BACKTEST_BEFUNDE.md,
„Swing-Optimierung" (Variante A7). tools/backtest_swing_opt.py nutzt dieselben Funktionen.

Fünfte Regel (`rule: snapback`, Konter-1 seit 04.12.2026, `config/snapback_15m.yaml`):
Gegenbewegung auf 15m-Kerzen — fällt der Kurs binnen einer Stunde um `snap_threshold`
(4 %), long; raus, wenn er die Hälfte davon zurückgeholt hat (+2 % ab Einstiegskerze)
oder nach `snap_hold_hours` (6 h). Nur long (`snap_long_only`), darum spot-tauglich.
Backtest: docs/BACKTEST_BEFUNDE.md, „Daytrading" (Nachbar D2 4 % nur long, besteht die
Kriterien NICHT — Paper-Experiment auf Nicis Wunsch). tools/backtest_day.py nutzt
dieselbe Funktion.

Sechste Regel (`rule: rotation`, Rotation-1, angelegt 17.12.2026, `config/rotation.yaml`):
wöchentliche Rotation über mehrere Coins — montags 00:00 UTC nach `rot_lookback`-Tage-
Rendite sortieren, die `rot_n` stärksten long, die schwächsten short (mit
`rot_sign_filter` long nur bei eigener Rendite > 0, short nur < 0). Anders als alle
anderen Regeln braucht sie ALLE Coins auf einmal: `evaluate_all()` statt `evaluate()`.
Funktionen in strategies/rotation.py; Backtest: docs/BACKTEST_BEFUNDE.md, „Aktive
Strategien" (R2 — besteht die Kriterien NICHT, Experiment). Breit-1
(`config/ema_4h_wide.yaml`) ist Swing-3 auf zwölf Coins mit fünf Plätzen; sind mehr
Signale da als Plätze, entscheidet `TrendVote.priority` (größter EMA-Abstand zuerst).

Kurse: öffentliche Kraken-Kerzen in EUR (kein Key nötig). Fusion liefert
die Ausführungspreise wie bei jeder anderen Strategie.
"""
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional

import pandas as pd

RULES = ['sma50', 'sma100', 'sma200', 'mom30', 'mom90']
MIN_VOTES = 3
# Längster Rückblick + Puffer; Kraken liefert bis zu 720 Kerzen
DAILY_HISTORY = 400
KRAKEN_MAX_CANDLES = 720


def rule_signal(close: pd.Series, rule: str) -> pd.Series:
    """True = die Regel will am Tagesschluss halten."""
    if rule.startswith('sma'):
        n = int(rule[3:])
        return close > close.rolling(n).mean()
    if rule.startswith('mom'):
        n = int(rule[3:])
        return close > close.shift(n)
    raise ValueError(rule)


def vote_count(close: pd.Series) -> pd.Series:
    """Anzahl der Regeln, die je Tag halten wollen (0–5)."""
    return sum(rule_signal(close, r).astype(int) for r in RULES)


def donchian_hold(high: pd.Series, low: pd.Series, close: pd.Series,
                  entry: int, exit: int) -> pd.Series:
    """
    Donchian-Ausbruch (Turtle-Regel): einsteigen, wenn der Schlusskurs über dem
    höchsten Hoch der vorigen `entry` Tage liegt; halten, bis er unter das
    tiefste Tief der vorigen `exit` Tage fällt. True = am Tagesschluss halten.

    Anders als die Mehrheitsregel hängt der Zustand vom Weg ab — dieselbe
    Kerze kann je nach Vorgeschichte halten oder nicht. Darum wird er über die
    ganze Historie fortgeschrieben; live und im Backtest dieselbe Funktion.
    """
    upper = high.rolling(entry).max().shift(1)
    lower = low.rolling(exit).min().shift(1)
    state = False
    out = []
    for c, up, lo in zip(close.to_numpy(), upper.to_numpy(), lower.to_numpy()):
        if not state and c > up:
            state = True
        elif state and c < lo:
            state = False
        out.append(state)
    return pd.Series(out, index=close.index)


def ema_direction(close: pd.Series, fast: int, slow: int) -> pd.Series:
    """
    +1 = long (schnelle EMA über der langsamen), -1 = short. Immer im Markt.
    Die EMA rechnet nur mit Vergangenem — kein Blick in die Zukunft. Erst nach
    einigen Vielfachen von `slow` Kerzen ist sie eingeschwungen.
    """
    a = close.ewm(span=fast).mean()
    b = close.ewm(span=slow).mean()
    return pd.Series((a > b).map({True: 1, False: -1}), index=close.index)


def ema_band_direction(close: pd.Series, fast: int, slow: int, band: float) -> pd.Series:
    """
    Wie ema_direction, aber mit Puffer: long erst, wenn die schnelle EMA mehr als
    `band` (Anteil, 0.01 = 1 %) über der langsamen liegt, short spiegelbildlich;
    dazwischen die bisherige Richtung halten (am Anfang: Vorzeichen des Abstands).
    Hängt vom Weg ab — über die ganze Historie fortgeschrieben.
    """
    a = close.ewm(span=fast).mean()
    b = close.ewm(span=slow).mean()
    out, state = [], 0
    for g in ((a - b) / b).to_numpy():
        if g > band:
            state = 1
        elif g < -band:
            state = -1
        elif state == 0:
            state = 1 if g > 0 else -1
        out.append(state)
    return pd.Series(out, index=close.index)


def higher_tf_direction(direction_hi: pd.Series, length_hi: pd.Timedelta,
                        index_lo: pd.Index, length_lo: pd.Timedelta) -> pd.Series:
    """
    Für jede kleine Kerze die Richtung der zuletzt ABGESCHLOSSENEN großen Kerze
    (Schlusszeit groß <= Schlusszeit klein). Kerzen sind nach ihrer Startzeit
    benannt; 0, solange noch keine große Kerze abgeschlossen ist.
    """
    hi = pd.DataFrame({'t': direction_hi.index + length_hi,
                       'v': direction_hi.to_numpy()}).sort_values('t')
    lo = pd.DataFrame({'t': index_lo + length_lo})
    merged = pd.merge_asof(lo, hi, on='t', direction='backward')
    return pd.Series(merged['v'].fillna(0).astype(int).to_numpy(), index=index_lo)


def snapback_state(close: pd.Series, threshold: float, hold_bars: int,
                   bars_per_hour: int = 4, long_only: bool = False) -> pd.Series:
    """
    Gegenbewegung: Kursänderung über die letzte Stunde <= -threshold → long,
    >= +threshold → short (nicht bei long_only). Einstieg nur beim Überschreiten
    der Schwelle (nicht, solange sie überschritten bleibt). Raus, wenn der
    Schlusskurs threshold/2 in Gewinnrichtung von der Einstiegskerze liegt oder
    nach hold_bars Kerzen. Hängt vom Weg ab — über die Historie fortgeschrieben.
    """
    c = close.to_numpy()
    r = (close / close.shift(bars_per_hour) - 1).to_numpy()
    out, state, entry, since = [], 0, 0.0, 0
    for i in range(len(c)):
        if state == 1 and (c[i] >= entry * (1 + threshold / 2) or i - since >= hold_bars):
            state = 0
        elif state == -1 and (c[i] <= entry * (1 - threshold / 2) or i - since >= hold_bars):
            state = 0
        if state == 0 and i > 0:
            if r[i] <= -threshold and not r[i - 1] <= -threshold:
                state, entry, since = 1, c[i], i
            elif not long_only and r[i] >= threshold and not r[i - 1] >= threshold:
                state, entry, since = -1, c[i], i
        out.append(state)
    return pd.Series(out, index=close.index)


def rsi_wilder(close: pd.Series, n: int) -> pd.Series:
    """RSI nach Wilder (geglättet mit 1/n). Nur Vergangenes, kein Blick in die Zukunft."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + up / down)


def rsi_swing(close: pd.Series, n: int, low: float, high: float) -> pd.Series:
    """
    +1 long ab RSI < low, -1 short ab RSI > high, dazwischen Richtung halten,
    0 vor dem ersten Extrem. Hängt vom Weg ab — über die ganze Historie fortgeschrieben.
    """
    out, state = [], 0
    for x in rsi_wilder(close, n).to_numpy():
        if x < low:
            state = 1
        elif x > high:
            state = -1
        out.append(state)
    return pd.Series(out, index=close.index)


@dataclass
class TrendVote:
    symbol: str
    votes: int
    hold: bool
    candle_date: datetime   # Datum der zuletzt abgeschlossenen Tageskerze (UTC)
    close: float
    rules: Dict[str, bool]
    # Nur Donchian: Kanal für die nächste Kerze (Ausbruchs-Hoch, Ausstiegs-Tief)
    upper: Optional[float] = None
    lower: Optional[float] = None
    # Nur EMA: +1 long / -1 short und die beiden Linien
    direction: Optional[int] = None
    ema_fast: Optional[float] = None
    ema_slow: Optional[float] = None
    # Nur RSI: aktueller Wert
    rsi: Optional[float] = None
    # Nur EMA mit trend_timeframe: Richtung des größeren Zeitrahmens
    trend: Optional[int] = None
    # Nur snapback: Kursänderung über die letzte Stunde
    move_1h: Optional[float] = None
    # Nur rotation: Rendite über den Rückblick am letzten Umschicht-Termin, Rang (1 = stärkste)
    ret: Optional[float] = None
    rank: Optional[int] = None
    of: Optional[int] = None
    # Reihenfolge, wenn mehr Signale da sind als freie Plätze (größer = zuerst)
    priority: float = 0.0

    @property
    def target(self) -> int:
        """Soll-Zustand: +1 long, -1 short, 0 draußen."""
        if self.direction is not None:
            return self.direction
        return 1 if self.hold else 0

    def describe(self) -> str:
        """Einzeiler für Log und Dashboard."""
        if self.rank is not None:
            verdict = {1: 'long', -1: 'short', 0: 'draußen'}[self.direction]
            return f"Rendite {self.ret:+.1%} · Rang {self.rank} von {self.of} → {verdict}"
        if self.move_1h is not None:
            verdict = {1: 'long', -1: 'short', 0: 'draußen'}[self.direction]
            price = f"{self.close:.2f}" if self.close >= 10 else f"{self.close:.4f}"
            return f"Schluss {price} · 1 h {self.move_1h:+.1%} → {verdict}"
        if self.rsi is not None:
            verdict = {1: 'long', -1: 'short', 0: 'draußen'}[self.direction]
            return f"Schluss {self.close:.4g} · RSI {self.rsi:.0f} → {verdict}"
        if self.direction is not None:
            verdict = {1: 'long', -1: 'short', 0: 'draußen'}[self.direction]
            f = (lambda x: f"{x:.2f}") if self.close >= 10 else (lambda x: f"{x:.4f}")
            extra = ''
            if self.trend is not None:
                extra = f" · großer Trend {({1: 'long', -1: 'short', 0: 'offen'})[self.trend]}"
            return (f"Schluss {f(self.close)} · EMA schnell {f(self.ema_fast)} · "
                    f"langsam {f(self.ema_slow)}{extra} → {verdict}")
        verdict = 'halten' if self.hold else 'draußen'
        if self.upper is not None:
            return (f"Schluss {self.close:.2f} · Hoch {self.upper:.2f} · Tief {self.lower:.2f} → {verdict}")
        ja = ', '.join(r for r, ok in self.rules.items() if ok) or 'keine'
        return f"{self.votes}/5 Regeln ({ja}) → {verdict}"


class DailyTrendStrategy:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.logger = logging.getLogger('DailyTrend')
        self.min_votes = int(self.config.get('min_votes', MIN_VOTES))
        self.rule = self.config.get('rule', 'vote')       # vote | donchian | ema | rsi | snapback | rotation
        self.entry_days = int(self.config.get('entry_days', 20))
        self.exit_days = int(self.config.get('exit_days', 10))
        self.ema_fast = int(self.config.get('ema_fast', 20))
        self.ema_slow = int(self.config.get('ema_slow', 50))
        self.rsi_period = int(self.config.get('rsi_period', 14))
        self.rsi_low = float(self.config.get('rsi_low', 30))
        self.rsi_high = float(self.config.get('rsi_high', 70))
        self.ema_band = float(self.config.get('ema_band', 0))
        self.trend_timeframe = self.config.get('trend_timeframe')   # z. B. '1d', nur rule: ema
        self.trend_length = (pd.Timedelta(self.trend_timeframe.replace('d', 'D').replace('m', 'min'))
                             if self.trend_timeframe else None)
        self.last_trend: Dict[str, pd.DataFrame] = {}
        self.snap_threshold = float(self.config.get('snap_threshold', 0.04))
        self.snap_hold_hours = float(self.config.get('snap_hold_hours', 6))
        self.snap_long_only = bool(self.config.get('snap_long_only', True))
        self.rot_lookback = int(self.config.get('rot_lookback', 28))
        self.rot_n = int(self.config.get('rot_n', 2))
        self.rot_sign_filter = bool(self.config.get('rot_sign_filter', False))
        self.rot_reverse = bool(self.config.get('rot_reverse', False))
        self.rot_weekday = int(self.config.get('rot_weekday', 6))   # 6 = Sonntagskerze, schließt Mo 00:00 UTC
        if self.rule not in ('vote', 'donchian', 'ema', 'rsi', 'snapback', 'rotation'):
            raise ValueError(f"daily_trend.rule unbekannt: {self.rule}")
        # Kerzenlänge: Tageskerzen für vote/donchian, 4h für ema, 1h für rsi (änderbar)
        default_tf = {'ema': '4h', 'rsi': '1h', 'snapback': '15m'}.get(self.rule, '1d')
        self.timeframe = self.config.get('timeframe', default_tf)
        self.candle_length = pd.Timedelta(self.timeframe.replace('d', 'D').replace('m', 'min'))
        self.history = DAILY_HISTORY if self.timeframe == '1d' else KRAKEN_MAX_CANDLES
        self.bars_per_hour = max(1, int(pd.Timedelta('1h') / self.candle_length))
        self.hold_bars = int(round(self.snap_hold_hours * self.bars_per_hour))
        self.last_votes: Dict[str, TrendVote] = {}
        self._exchange = None

    @staticmethod
    def kraken_symbol(symbol: str) -> str:
        """BTC_EUR -> BTC/EUR"""
        return symbol.replace('_', '/')

    @property
    def cross_sectional(self) -> bool:
        """True: die Regel vergleicht Coins untereinander und braucht alle auf einmal."""
        return self.rule == 'rotation'

    @property
    def label(self) -> str:
        if self.rule == 'rotation':
            day = ['dienstags', 'mittwochs', 'donnerstags', 'freitags', 'samstags', 'sonntags', 'montags'][self.rot_weekday]
            sides = ('schwächste long, stärkste short' if self.rot_reverse
                     else 'stärkste long, schwächste short')
            text = (f"Rotation {day} nach {self.rot_lookback}-Tage-Rendite, "
                    f"{self.rot_n} {sides}")
            if self.rot_sign_filter:
                text += ", long nur im Plus, short nur im Minus"
            return text
        if self.rule == 'snapback':
            side = 'nur long' if self.snap_long_only else 'long/short'
            return (f"Gegenbewegung auf {self.timeframe}-Kerzen ab {self.snap_threshold:.0%} in 1 h, "
                    f"raus bei halber Erholung oder nach {self.snap_hold_hours:g} h, {side}")
        if self.rule == 'rsi':
            return (f"RSI {self.rsi_period} auf {self.timeframe}-Kerzen, long unter "
                    f"{self.rsi_low:g}, short über {self.rsi_high:g}")
        if self.rule == 'ema':
            text = f"EMA {self.ema_fast}/{self.ema_slow} auf {self.timeframe}-Kerzen, long/short"
            if self.ema_band:
                text += f", Puffer {self.ema_band:.1%}"
            if self.trend_timeframe:
                text += f", nur mit dem {self.trend_timeframe}-Trend"
            return text
        if self.rule == 'donchian':
            return f"Donchian {self.entry_days}/{self.exit_days} Tage"
        return f"mindestens {self.min_votes} von 5 Regeln"

    async def fetch_daily(self, symbol: str) -> Optional[pd.DataFrame]:
        """Abgeschlossene Kerzen (Hoch, Tief, Schluss) von Kraken, ältestes zuerst.
        Name aus der Tageskerzen-Zeit — die Kerzenlänge kommt aus `timeframe`."""
        import ccxt.async_support as ccxt
        if self._exchange is None:
            self._exchange = ccxt.kraken({'enableRateLimit': True})
        rows = await self._exchange.fetch_ohlcv(
            self.kraken_symbol(symbol), self.timeframe, limit=self.history
        )
        if not rows:
            return None
        if self.trend_timeframe:
            # Größerer Zeitrahmen für den Filter; fehlt er, entscheidet evaluate() nicht
            trend_rows = await self._exchange.fetch_ohlcv(
                self.kraken_symbol(symbol), self.trend_timeframe, limit=DAILY_HISTORY
            )
            if trend_rows:
                self.last_trend[symbol] = self.closed_candles(trend_rows, length=self.trend_length)
            else:
                self.last_trend.pop(symbol, None)
        return self.closed_candles(rows)

    def closed_candles(self, rows, now: Optional[datetime] = None,
                       length: Optional[pd.Timedelta] = None) -> pd.DataFrame:
        """Rohdaten → DataFrame ohne die noch offene Kerze (nur auf abgeschlossenen entscheiden)."""
        df = pd.DataFrame(rows, columns=['ts', 'open', 'high', 'low', 'close', 'volume'])
        df = df.drop_duplicates(subset='ts', keep='last')
        df['date'] = pd.to_datetime(df['ts'], unit='ms')
        now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        if now.tzinfo is not None:
            now = now.tz_convert(None)   # Kraken-Zeitstempel sind UTC ohne Zone
        df = df[df['date'] + (length if length is not None else self.candle_length) <= now]
        return df.set_index('date')[['high', 'low', 'close']].astype(float)

    def evaluate_all(self, frames: Dict[str, pd.DataFrame]) -> Dict[str, TrendVote]:
        """
        Rotation: Soll für alle Coins auf einmal. Leeres Ergebnis heißt „nicht
        entscheiden" (Positionen bleiben, wie sie sind) — etwa wenn einer Coin die
        letzte Tageskerze noch fehlt: eine Rangliste mit Lücke wäre eine andere Rangliste.
        """
        # Erst hier laden: die Backtest-Werkzeuge holen diese Datei einzeln (ohne Paket)
        from strategies.rotation import rotation_targets
        need = self.rot_lookback + 8        # Rückblick plus eine volle Woche bis zum ersten Termin
        usable = {s: d for s, d in frames.items() if d is not None and len(d) > need}
        if len(usable) < 2 * self.rot_n:
            self.logger.warning(f"Rotation: nur {len(usable)} Coins mit genug Tageskerzen — keine Entscheidung")
            return {}
        last = {d.index[-1] for d in usable.values()}
        if len(last) != 1:
            self.logger.warning("Rotation: letzte Tageskerze fehlt bei einem Teil der Coins — keine Entscheidung")
            return {}
        close = pd.DataFrame({s: d['close'] for s, d in usable.items()})
        targets = rotation_targets(close, self.rot_lookback, self.rot_n, reverse=self.rot_reverse,
                                   sign_filter=self.rot_sign_filter, weekday=self.rot_weekday)
        dates = close.index[close.index.weekday == self.rot_weekday]
        if len(dates) == 0:
            return {}
        ret = (close / close.shift(self.rot_lookback) - 1).loc[dates[-1]]
        if ret.isna().any():
            self.logger.warning("Rotation: Lücke in den Tageskerzen am Umschicht-Termin — keine Entscheidung")
            return {}
        ranks = ret.rank(ascending=False, method='first').astype(int)
        votes = {}
        for symbol in usable:
            direction = int(targets[symbol].iloc[-1])
            votes[symbol] = TrendVote(
                symbol=symbol,
                votes=direction,
                hold=direction > 0,
                candle_date=close.index[-1].to_pydatetime(),
                close=float(close[symbol].iloc[-1]),
                rules={'rotation': direction > 0},
                direction=direction,
                ret=float(ret[symbol]),
                rank=int(ranks[symbol]),
                of=len(usable),
                priority=abs(float(ret[symbol])),
            )
        self.last_votes = dict(votes)
        return votes

    def evaluate(self, symbol: str, daily: pd.DataFrame,
                 trend: Optional[pd.DataFrame] = None) -> Optional[TrendVote]:
        if self.rule == 'rotation':
            raise ValueError("rule: rotation braucht alle Coins — evaluate_all() benutzen")
        if self.rule == 'donchian':
            need = self.entry_days * 3
        elif self.rule == 'ema':
            need = self.ema_slow * 3   # EMA eingeschwungen
        elif self.rule == 'rsi':
            need = self.rsi_period * 10   # RSI eingeschwungen
        elif self.rule == 'snapback':
            need = 2 * self.bars_per_hour + self.hold_bars
        else:
            need = max(int(r[3:]) for r in RULES)
        if daily is None or len(daily) <= need:
            self.logger.warning(f"{symbol}: zu wenig Kerzen ({0 if daily is None else len(daily)})")
            return None
        close = daily['close']
        if self.rule == 'snapback':
            direction = int(snapback_state(close, self.snap_threshold, self.hold_bars,
                                           self.bars_per_hour, self.snap_long_only).iloc[-1])
            vote = TrendVote(
                symbol=symbol,
                votes=direction,
                hold=direction > 0,
                candle_date=close.index[-1].to_pydatetime(),
                close=float(close.iloc[-1]),
                rules={'gegenbewegung': direction > 0},
                direction=direction,
                move_1h=float(close.iloc[-1] / close.iloc[-1 - self.bars_per_hour] - 1),
            )
            self.last_votes[symbol] = vote
            return vote
        if self.rule == 'rsi':
            direction = int(rsi_swing(close, self.rsi_period, self.rsi_low, self.rsi_high).iloc[-1])
            vote = TrendVote(
                symbol=symbol,
                votes=direction,
                hold=direction > 0,
                candle_date=close.index[-1].to_pydatetime(),
                close=float(close.iloc[-1]),
                rules={'rsi': direction > 0},
                direction=direction,
                rsi=float(rsi_wilder(close, self.rsi_period).iloc[-1]),
            )
            self.last_votes[symbol] = vote
            return vote
        if self.rule == 'ema':
            fast = close.ewm(span=self.ema_fast).mean()
            slow = close.ewm(span=self.ema_slow).mean()
            if self.ema_band:
                series = ema_band_direction(close, self.ema_fast, self.ema_slow, self.ema_band)
            else:
                series = ema_direction(close, self.ema_fast, self.ema_slow)
            direction = int(series.iloc[-1])
            big = None
            if self.trend_timeframe:
                trend = trend if trend is not None else self.last_trend.get(symbol)
                if trend is None or len(trend) <= self.ema_slow * 3:
                    self.logger.warning(f"{symbol}: zu wenig {self.trend_timeframe}-Kerzen für den Trendfilter")
                    return None
                big = int(higher_tf_direction(
                    ema_direction(trend['close'], self.ema_fast, self.ema_slow),
                    self.trend_length, close.index[-1:], self.candle_length).iloc[-1])
                if big != direction:
                    direction = 0
            vote = TrendVote(
                symbol=symbol,
                votes=direction,
                hold=direction > 0,
                candle_date=close.index[-1].to_pydatetime(),
                close=float(close.iloc[-1]),
                rules={'ema': direction > 0},
                direction=direction,
                ema_fast=float(fast.iloc[-1]),
                ema_slow=float(slow.iloc[-1]),
                trend=big,
                priority=abs(float(fast.iloc[-1] / slow.iloc[-1] - 1)),
            )
            self.last_votes[symbol] = vote
            return vote
        if self.rule == 'donchian':
            hold = bool(donchian_hold(daily['high'], daily['low'], close,
                                      self.entry_days, self.exit_days).iloc[-1])
            vote = TrendVote(
                symbol=symbol,
                votes=int(hold),
                hold=hold,
                candle_date=close.index[-1].to_pydatetime(),
                close=float(close.iloc[-1]),
                rules={'ausbruch': hold},
                upper=float(daily['high'].iloc[-self.entry_days:].max()),
                lower=float(daily['low'].iloc[-self.exit_days:].min()),
            )
            self.last_votes[symbol] = vote
            return vote
        rules = {r: bool(rule_signal(close, r).iloc[-1]) for r in RULES}
        votes = sum(rules.values())
        vote = TrendVote(
            symbol=symbol,
            votes=votes,
            hold=votes >= self.min_votes,
            candle_date=close.index[-1].to_pydatetime(),
            close=float(close.iloc[-1]),
            rules=rules,
        )
        self.last_votes[symbol] = vote
        return vote

    async def close(self):
        if self._exchange is not None:
            await self._exchange.close()
            self._exchange = None
