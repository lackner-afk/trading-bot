"""Rotation, Donchian long/short, Gewinnmitnahme und der Depot-Simulator (ohne Netz)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

from strategies import rotation as rot

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import backtest_aktiv as ba  # noqa: E402


def test_rotation_row_staerkste_long_schwaechste_short():
    r = pd.Series({'A': 0.10, 'B': -0.05, 'C': 0.30, 'D': -0.20, 'E': 0.01})
    assert rot.rotation_row(r, 2).to_dict() == {'A': 1, 'B': -1, 'C': 1, 'D': -1, 'E': 0}
    assert rot.rotation_row(r, 2, reverse=True).to_dict() == {'A': -1, 'B': 1, 'C': -1, 'D': 1, 'E': 0}


def test_rotation_row_vorzeichen_und_luecken():
    # Alle im Minus: mit Vorzeichen-Filter keine Longs
    r = pd.Series({'A': -0.01, 'B': -0.05, 'C': -0.02, 'D': -0.20})
    assert rot.rotation_row(r, 2, sign_filter=True).to_dict() == {'A': 0, 'B': -1, 'C': 0, 'D': -1}
    # Zu wenige Coins mit Rendite: nichts tun
    r = pd.Series({'A': 0.1, 'B': np.nan, 'C': np.nan, 'D': -0.2})
    assert not rot.rotation_row(r, 2).any()


def test_rotation_targets_wechselt_nur_am_termin_und_sieht_nichts_voraus():
    idx = pd.date_range('2024-01-01', periods=60)          # 01.01.2024 ist ein Montag
    rng = np.random.default_rng(1)
    close = pd.DataFrame(100 * np.exp(rng.normal(0, 0.03, (60, 5)).cumsum(axis=0)),
                         index=idx, columns=list('ABCDE'))
    tg = rot.rotation_targets(close, 7, 2)
    changed = tg.ne(tg.shift()).any(axis=1)
    assert set(idx[changed][1:].weekday) <= {6}             # nur an Sonntagskerzen
    assert (tg.loc[idx[idx.weekday == 6][2:]] == 1).sum(axis=1).eq(2).all()
    # Spätere Kurse ändern frühere Entscheidungen nicht
    cut = rot.rotation_targets(close.iloc[:40], 7, 2)
    pd.testing.assert_frame_equal(cut, tg.iloc[:40])


def test_donchian_ls_beide_richtungen():
    c = pd.Series([10.0] * 5 + [12, 12, 12, 9, 9, 7, 7, 7, 11])
    s = rot.donchian_ls(c, c, c, 3, 2)
    #   Ausbruch hoch → +1; Schluss 9 unter dem 2er-Tief → raus und (unter 3er-Tief) short
    assert list(s) == [0] * 5 + [1, 1, 1, -1, -1, -1, -1, -1, 1]


def test_gewinnmitnahme_und_wiedereinstieg():
    close = pd.Series([100.0, 100, 104, 107, 106, 103, 108, 100])
    base = pd.Series([1, 1, 1, 1, 1, 1, 1, -1])
    ema = pd.Series([100.0, 100, 101, 102, 103, 104, 104, 104])
    atr = pd.Series(2.0, index=close.index)
    s = rot.take_profit_reentry(base, close, ema, atr, 3.0)
    # Einstieg 100; 107 ≥ 100 + 3·2 → raus; 103 ≤ EMA 104 → wieder rein; Trendwechsel → short
    assert list(s) == [1, 1, 1, 0, 0, 1, 1, -1]


def _flat(n=10, cols=('A', 'B')):
    idx = pd.date_range('2024-01-01', periods=n)
    return pd.DataFrame(100.0, index=idx, columns=list(cols)), idx


def test_simulator_gebuehr_long_und_short():
    opens, idx = _flat()
    tg = pd.DataFrame(0, index=idx, columns=opens.columns)
    tg.loc[idx[1]:idx[4], 'A'] = 1
    tg.loc[idx[1]:idx[4], 'B'] = -1
    r, dd, n, eq = ba.simulate(opens, tg, None, idx[0], None, 1.0, fee=0.0025, borrow=0.0)
    # Flacher Kurs: je Position 20 % → Verlust nur Gebühren (Kauf auf 0,2, Verkauf auf 0,2)
    assert r == pytest.approx(-4 * 0.2 * 0.0025, rel=1e-9)
    # Leihe nur für den Short: 4 Kerzen gehalten
    r2, *_ = ba.simulate(opens, tg, None, idx[0], None, 1.0, fee=0.0, borrow=0.001)
    assert r2 == pytest.approx(-0.2 * 0.001 * 4, rel=1e-9)


def test_simulator_short_verdient_am_fall_und_handelt_zur_naechsten_eroeffnung():
    idx = pd.date_range('2024-01-01', periods=6)
    opens = pd.DataFrame({'A': [100.0, 100, 100, 90, 80, 80]}, index=idx)
    tg = pd.DataFrame({'A': [0, -1, -1, 0, 0, 0]}, index=idx)
    r, *_ = ba.simulate(opens, tg, None, idx[0], None, 1.0, fee=0.0, borrow=0.0)
    # Soll ab Schluss Kerze 1 → Einstieg Eröffnung Kerze 2 (100), Ausstieg Eröffnung Kerze 4 (80)
    assert r == pytest.approx(0.2 * 0.20, rel=1e-9)


def test_simulator_plaetze_nach_prioritaet_und_ohne_verdraengen():
    opens, idx = _flat(cols=('A', 'B', 'C'))
    tg = pd.DataFrame(1, index=idx, columns=opens.columns)
    tg.loc[idx[0]:idx[2], 'C'] = 0                           # C will erst später
    pr = pd.DataFrame({'A': 1.0, 'B': 2.0, 'C': 9.0}, index=idx)
    _, _, n, eq = ba.simulate(opens, tg, pr, idx[0], None, 1.0, max_pos=2, fee=0.0, borrow=0.0)
    assert n * (idx[-1] - idx[1]).days / 30 == pytest.approx(2)   # A und B drin, C verdrängt niemanden
    opens.loc[idx[1]:, 'A'] = 200.0                          # nur wer drin ist, verdient
    r, *_ = ba.simulate(opens, tg, pr, idx[2], None, 1.0, max_pos=1, fee=0.0, borrow=0.0)
    assert r == pytest.approx(0.0)                           # Platz ging an B (höhere Priorität)


# --- Rotation-1 und Breit-1 im Bot ---

from strategies.daily_trend import DailyTrendStrategy, TrendVote  # noqa: E402
from tests.conftest import run  # noqa: E402

COINS = ['BTC_EUR', 'ETH_EUR', 'SOL_EUR', 'XRP_EUR', 'ADA_EUR', 'DOGE_EUR']


def _daily(growth, days=70, end='2026-12-13'):
    """Tageskerzen mit festem Tageswachstum; letzte Kerze = Sonntag, 13.12.2026."""
    idx = pd.date_range(end=end, periods=days)
    close = pd.Series(100 * (1 + growth) ** np.arange(days), index=idx)
    return pd.DataFrame({'high': close, 'low': close, 'close': close})


def _frames(growths):
    return {s: _daily(g) for s, g in zip(COINS, growths)}


def test_evaluate_all_rangliste_und_vorzeichen():
    strat = DailyTrendStrategy({'rule': 'rotation', 'rot_sign_filter': True})
    votes = strat.evaluate_all(_frames([0.01, 0.005, 0.002, 0.001, -0.002, -0.01]))
    assert {s: v.direction for s, v in votes.items()} == {
        'BTC_EUR': 1, 'ETH_EUR': 1, 'SOL_EUR': 0, 'XRP_EUR': 0, 'ADA_EUR': -1, 'DOGE_EUR': -1}
    assert votes['BTC_EUR'].rank == 1 and votes['DOGE_EUR'].rank == 6 and votes['BTC_EUR'].of == 6
    assert 'Rang 1 von 6' in votes['BTC_EUR'].describe() and votes['BTC_EUR'].describe().endswith('long')
    # Alles im Plus: mit Vorzeichen-Filter keine Shorts
    votes = strat.evaluate_all(_frames([0.01, 0.005, 0.004, 0.003, 0.002, 0.001]))
    assert sorted(v.direction for v in votes.values()) == [0, 0, 0, 0, 1, 1]
    assert 'Rotation montags' in strat.label


def test_evaluate_all_entscheidet_nicht_mit_luecken():
    strat = DailyTrendStrategy({'rule': 'rotation'})
    frames = _frames([0.01, 0.005, 0.002, 0.001, -0.002, -0.01])
    frames['SOL_EUR'] = frames['SOL_EUR'].iloc[:-1]          # letzte Tageskerze fehlt noch
    assert strat.evaluate_all(frames) == {}
    assert strat.evaluate_all({s: frames[s] for s in COINS[:3]}) == {}   # weniger als 2·n Coins
    with pytest.raises(ValueError):
        strat.evaluate('BTC_EUR', frames['BTC_EUR'])


def test_rangliste_gilt_bis_zum_naechsten_montag():
    """Kerzen von Montag bis Samstag ändern das Soll nicht — erst die Sonntagskerze."""
    strat = DailyTrendStrategy({'rule': 'rotation'})
    frames = _frames([0.01, 0.005, 0.002, 0.001, -0.002, -0.01])
    crash = {s: pd.concat([d, pd.DataFrame({c: [1.0, 1.0] for c in d.columns},      # BTC bricht Mo/Di ein
                                           index=pd.date_range('2026-12-14', periods=2))])
             if s == 'BTC_EUR' else
             pd.concat([d, pd.DataFrame({c: [d.close.iloc[-1]] * 2 for c in d.columns},
                                        index=pd.date_range('2026-12-14', periods=2))])
             for s, d in frames.items()}
    assert strat.evaluate_all(crash)['BTC_EUR'].direction == 1


def _rotation_bot(make_bot, frames, **cfg):
    bot = make_bot({'general': {'start_capital': 1000},
                    'exchange_rules': {'spot_only': False},
                    'strategies': {'momentum': {'pairs': list(COINS)},
                                   'daily_trend': {'enabled': True, 'rule': 'rotation', **cfg}},
                    'risk': {'max_concurrent_positions': 4}},
                   prices={s: 100.0 for s in COINS})

    async def fetch_daily(symbol):
        if frames.get(symbol) is None:
            raise RuntimeError('Kraken nicht erreichbar')
        return frames[symbol]

    bot.daily_trend.fetch_daily = fetch_daily
    return bot


def _one_round(bot, done):
    import asyncio

    async def go():
        bot.running = True
        task = asyncio.create_task(bot._daily_trend_loop())
        for _ in range(100):
            await asyncio.sleep(0.01)
            if done():
                break
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    run(go())


def test_rotation_bot_oeffnet_zwei_long_zwei_short_und_schichtet_um(make_bot):
    frames = _frames([0.01, 0.005, 0.002, 0.001, -0.002, -0.01])
    bot = _rotation_bot(make_bot, frames)
    _one_round(bot, lambda: len(bot.portfolio.positions) == 4)
    assert {s: p.side for s, p in bot.portfolio.positions.items()} == {
        'BTC_EUR': 'long', 'ETH_EUR': 'long', 'ADA_EUR': 'short', 'DOGE_EUR': 'short'}
    # Neue Woche: BTC ist jetzt die schwächste, SOL die stärkste
    frames.update(_frames([-0.02, 0.005, 0.02, 0.001, -0.002, -0.01]))
    _one_round(bot, lambda: bot.portfolio.positions.get('BTC_EUR') is not None
               and bot.portfolio.positions['BTC_EUR'].side == 'short')
    assert {s: p.side for s, p in bot.portfolio.positions.items()} == {
        'SOL_EUR': 'long', 'ETH_EUR': 'long', 'BTC_EUR': 'short', 'DOGE_EUR': 'short'}


def test_rotation_bot_haelt_still_wenn_eine_coin_nicht_ladbar_ist(make_bot):
    frames = _frames([0.01, 0.005, 0.002, 0.001, -0.002, -0.01])
    bot = _rotation_bot(make_bot, frames)
    _one_round(bot, lambda: len(bot.portfolio.positions) == 4)
    before = dict(bot.portfolio.positions)
    frames.update(_frames([-0.02, 0.005, 0.02, 0.001, -0.002, -0.01]))
    frames['XRP_EUR'] = None                                  # Abruf scheitert → keine Rangliste
    _one_round(bot, lambda: False)
    assert bot.portfolio.positions == before and len(bot.portfolio.trades) == 0


def _gap_vote(symbol, direction, gap):
    return TrendVote(symbol=symbol, votes=direction, hold=direction > 0,
                     candle_date=pd.Timestamp('2026-01-01').to_pydatetime(), close=1.0,
                     rules={'ema': direction > 0}, direction=direction,
                     ema_fast=1.0 + gap, ema_slow=1.0, priority=gap)


def test_freie_plaetze_gehen_an_die_hoechste_prioritaet_und_niemand_wird_verdraengt(make_bot):
    gaps = {'BTC_EUR': 0.01, 'ETH_EUR': 0.05, 'SOL_EUR': 0.03}
    bot = make_bot({'general': {'start_capital': 1000},
                    'exchange_rules': {'spot_only': False},
                    'strategies': {'momentum': {'pairs': list(gaps)},
                                   'daily_trend': {'enabled': True, 'rule': 'ema'}},
                    'risk': {'max_concurrent_positions': 2}})

    async def fetch_daily(symbol):
        return symbol

    bot.daily_trend.fetch_daily = fetch_daily
    bot.daily_trend.evaluate = lambda symbol, daily: _gap_vote(symbol, -1, gaps[symbol])
    _one_round(bot, lambda: len(bot.portfolio.positions) == 2)
    assert set(bot.portfolio.positions) == {'ETH_EUR', 'SOL_EUR'}     # nicht BTC, obwohl oben in der Liste
    gaps['BTC_EUR'] = 0.50                                             # später stärker — verdrängt trotzdem niemanden
    _one_round(bot, lambda: False)
    assert set(bot.portfolio.positions) == {'ETH_EUR', 'SOL_EUR'}


def test_ema_vote_traegt_den_abstand_als_prioritaet():
    strat = DailyTrendStrategy({'rule': 'ema', 'timeframe': '4h'})
    idx = pd.date_range('2024-01-01', periods=300, freq='4h')
    close = pd.Series(np.linspace(200, 100, 300), index=idx)
    vote = strat.evaluate('BTC_EUR', pd.DataFrame({'high': close, 'low': close, 'close': close}))
    assert vote.direction == -1
    assert vote.priority == pytest.approx(abs(vote.ema_fast / vote.ema_slow - 1))


def test_simulator_fuenfter_platz_passt_wie_im_bot():
    """Einstiegsgebühr wird erst beim Schließen gebucht: 5 × 20 % gehen ins Guthaben."""
    opens, idx = _flat(cols=('A', 'B', 'C', 'D', 'E'))
    tg = pd.DataFrame(1, index=idx, columns=opens.columns)
    r, _, n, eq = ba.simulate(opens, tg, None, idx[0], None, 1.0, max_pos=5, fee=0.0025, borrow=0.0)
    assert n * (idx[-1] - idx[1]).days / 30 == pytest.approx(5)
    assert r == pytest.approx(-5 * 0.2 * 0.0025, rel=1e-9)     # Kapitalkurve kennt die Gebühr trotzdem
