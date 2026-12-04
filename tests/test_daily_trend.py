"""Tagestrend: Regeln ohne Blick in die Zukunft, Abgleich-Schritt im Bot."""
import numpy as np
import pandas as pd
import pytest

from strategies.daily_trend import (DailyTrendStrategy, TrendVote, donchian_hold, ema_band_direction,
                                   ema_direction, higher_tf_direction, rsi_swing, snapback_state,
                                   vote_count)
from tests.conftest import run


def _frame(close):
    close = pd.Series(close, index=pd.date_range('2024-01-01', periods=len(close)), dtype=float)
    return pd.DataFrame({'high': close * 1.01, 'low': close * 0.99, 'close': close})


def test_donchian_einstieg_und_ausstieg():
    # 25 Tage flach, Ausbruch, dann Absturz unter das 10-Tage-Tief
    df = _frame([100] * 25 + [110, 112, 114] + [80])
    hold = donchian_hold(df.high, df.low, df.close, 20, 10)
    assert not hold.iloc[24]
    assert hold.iloc[25] and hold.iloc[27]
    assert not hold.iloc[28]


def test_donchian_kanal_schliesst_die_aktuelle_kerze_aus():
    """Ein neues Hoch allein reicht nicht: der Schluss muss über dem Hoch der VORIGEN Tage liegen."""
    df = _frame([100] * 30)
    df.iloc[-1, df.columns.get_loc('high')] = 150.0   # nur Docht, Schluss bleibt 100
    assert not donchian_hold(df.high, df.low, df.close, 20, 10).iloc[-1]


@pytest.mark.parametrize('rule', ['donchian', 'vote'])
def test_kein_blick_in_die_zukunft(rule):
    """Der Zustand an Tag t darf sich nicht ändern, wenn spätere Kerzen dazukommen."""
    rng = np.random.default_rng(7)
    df = _frame(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 400))))
    full = donchian_hold(df.high, df.low, df.close, 20, 10) if rule == 'donchian' else vote_count(df.close) >= 3
    for t in (250, 300, 399):
        part = df.iloc[:t + 1]
        cut = donchian_hold(part.high, part.low, part.close, 20, 10) if rule == 'donchian' else vote_count(part.close) >= 3
        assert bool(cut.iloc[-1]) == bool(full.iloc[t])


def test_evaluate_braucht_genug_historie():
    strat = DailyTrendStrategy({'rule': 'donchian'})
    assert strat.evaluate('BTC_EUR', _frame([100] * 60)) is None
    vote = strat.evaluate('BTC_EUR', _frame([100] * 70 + [120]))
    assert vote.hold and vote.upper == pytest.approx(120 * 1.01)


def _vote(symbol, hold):
    return TrendVote(symbol=symbol, votes=int(hold), hold=hold, candle_date=pd.Timestamp('2026-01-01').to_pydatetime(),
                     close=1.0, rules={'ausbruch': hold}, upper=1.0, lower=1.0)


def _bot_with_votes(make_bot, votes, fail=()):
    bot = make_bot()

    async def fetch_daily(symbol):
        if symbol in fail:
            raise RuntimeError('Kraken nicht erreichbar')
        return symbol

    bot.daily_trend.fetch_daily = fetch_daily
    bot.daily_trend.evaluate = lambda symbol, daily: _vote(symbol, votes[symbol])
    return bot


def test_schritt_kauft_und_verkauft(make_bot):
    votes = {'BTC_EUR': True}
    bot = _bot_with_votes(make_bot, votes)
    run(bot._daily_trend_step('BTC_EUR', {}))
    assert bot.portfolio.positions['BTC_EUR'].market_type == 'daily_trend'
    votes['BTC_EUR'] = False
    run(bot._daily_trend_step('BTC_EUR', {}))
    assert bot.portfolio.positions == {}


def test_schritt_ohne_frischen_preis_handelt_nicht(make_bot):
    bot = _bot_with_votes(make_bot, {'BTC_EUR': True})
    bot.crypto_feed.prices.pop('BTC_EUR')
    run(bot._daily_trend_step('BTC_EUR', {}))
    assert bot.portfolio.positions == {}


def test_schritt_kauft_nicht_nach_tageslimit(make_bot):
    bot = _bot_with_votes(make_bot, {'BTC_EUR': True})
    bot.portfolio.daily_start_balance = bot.portfolio.equity / 0.85
    run(bot._daily_trend_step('BTC_EUR', {}))
    assert bot.portfolio.positions == {}


def test_fehler_bei_einer_coin_stoppt_die_anderen_nicht(make_bot):
    bot = _bot_with_votes(make_bot, {'BTC_EUR': True, 'ETH_EUR': True, 'SOL_EUR': True})

    def evaluate(symbol, daily):
        if symbol == 'BTC_EUR':
            raise ValueError('kaputte Kerze')
        return _vote(symbol, True)

    bot.daily_trend.evaluate = evaluate
    bot.running = True

    async def one_round():
        import asyncio
        task = asyncio.create_task(bot._daily_trend_loop())
        for _ in range(50):
            await asyncio.sleep(0.01)
            if len(bot.portfolio.positions) == 2:
                break
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    run(one_round())
    assert set(bot.portfolio.positions) == {'ETH_EUR', 'SOL_EUR'}


# --- EMA 20/50 long/short (Swing-1) ---

def test_ema_richtung_ohne_blick_in_die_zukunft():
    rng = np.random.default_rng(11)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 600))))
    full = ema_direction(close, 20, 50)
    assert set(full.unique()) <= {1, -1}
    for t in (200, 400, 599):
        assert ema_direction(close.iloc[:t + 1], 20, 50).iloc[-1] == full.iloc[t]


def test_ema_evaluate_long_und_short():
    strat = DailyTrendStrategy({'rule': 'ema'})
    assert strat.timeframe == '4h'
    up = _frame(np.linspace(100, 200, 200))
    down = _frame(np.linspace(200, 100, 200))
    assert strat.evaluate('BTC_EUR', up).target == 1
    vote = strat.evaluate('BTC_EUR', down)
    assert vote.target == -1 and not vote.hold
    assert 'short' in vote.describe()
    assert strat.evaluate('BTC_EUR', up.iloc[:150]) is None   # EMA noch nicht eingeschwungen


def test_offene_kerze_wird_verworfen():
    strat = DailyTrendStrategy({'rule': 'ema', 'timeframe': '4h'})
    t0 = pd.Timestamp('2026-11-24 00:00')
    rows = [[int((t0 + pd.Timedelta(hours=4 * i)).timestamp() * 1000), 1, 1, 1, 1, 1] for i in range(3)]
    # 09:00: 00:00 und 04:00 sind zu, die 08:00-Kerze läuft noch
    df = strat.closed_candles(rows, now=pd.Timestamp('2026-11-24 09:00', tz='UTC'))
    assert list(df.index) == [t0, t0 + pd.Timedelta(hours=4)]
    day = DailyTrendStrategy({'rule': 'donchian'})
    rows = [[int((t0 + pd.Timedelta(days=i)).timestamp() * 1000), 1, 1, 1, 1, 1] for i in range(2)]
    assert len(day.closed_candles(rows, now=pd.Timestamp('2026-11-25 23:00', tz='UTC'))) == 1


def _dir_vote(symbol, direction):
    return TrendVote(symbol=symbol, votes=direction, hold=direction > 0,
                     candle_date=pd.Timestamp('2026-01-01').to_pydatetime(), close=1.0,
                     rules={'ema': direction > 0}, direction=direction, ema_fast=1.0, ema_slow=1.0)


def _ema_bot(make_bot, dirs, spot_only=False):
    bot = make_bot({'general': {'start_capital': 1000},
                    'exchange_rules': {'spot_only': spot_only},
                    'strategies': {'daily_trend': {'rule': 'ema'}},
                    'risk': {'max_concurrent_positions': 4}})

    async def fetch_daily(symbol):
        return symbol

    bot.daily_trend.fetch_daily = fetch_daily
    bot.daily_trend.evaluate = lambda symbol, daily: _dir_vote(symbol, dirs[symbol])
    return bot


def test_ema_wechselt_von_long_auf_short(make_bot):
    dirs = {'BTC_EUR': 1}
    bot = _ema_bot(make_bot, dirs)
    run(bot._daily_trend_step('BTC_EUR', {}))
    assert bot.portfolio.positions['BTC_EUR'].side == 'long'
    run(bot._daily_trend_step('BTC_EUR', {}))           # gleiche Richtung: nichts tun
    assert len(bot.portfolio.trades) == 0
    dirs['BTC_EUR'] = -1
    run(bot._daily_trend_step('BTC_EUR', {}))
    pos = bot.portfolio.positions['BTC_EUR']
    assert pos.side == 'short' and pos.leverage == 1 and pos.size == pytest.approx(200, rel=0.01)
    assert len(bot.portfolio.trades) == 1


def test_short_gewinnt_wenn_der_kurs_faellt(make_bot):
    bot = _ema_bot(make_bot, {'BTC_EUR': -1})
    run(bot._daily_trend_step('BTC_EUR', {}))
    trade = bot.portfolio.close_position('BTC_EUR', exit_price=45000.0, fees=0.0, strategy='daily_trend')
    assert trade.side == 'short' and trade.pnl > 15   # 200 € · 10 % minus Einstiegsgebühr


def test_spot_bot_shortet_nie(make_bot):
    """Panda-9 und Trend-1 bleiben spot_only: ein Short-Soll heißt dort draußen bleiben."""
    bot = _ema_bot(make_bot, {'BTC_EUR': -1}, spot_only=True)
    run(bot._daily_trend_step('BTC_EUR', {}))
    assert bot.portfolio.positions == {}


# --- RSI 14 gegen den Swing (Swing-2) ---

def test_rsi_swing_ohne_blick_in_die_zukunft():
    rng = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 800))))
    full = rsi_swing(close, 14, 30, 70)
    assert set(full.unique()) <= {1, 0, -1}
    for t in (300, 500, 799):
        assert rsi_swing(close.iloc[:t + 1], 14, 30, 70).iloc[-1] == full.iloc[t]


def test_rsi_evaluate_dreht_gegen_den_swing():
    strat = DailyTrendStrategy({'rule': 'rsi'})
    assert strat.timeframe == '1h'
    up = _frame(np.linspace(100, 200, 200))          # stark gestiegen → RSI hoch → short
    down = _frame(np.linspace(200, 100, 200))        # stark gefallen → RSI tief → long
    vote = strat.evaluate('BTC_EUR', up)
    assert vote.target == -1 and 'short' in vote.describe() and vote.rsi > 70
    assert strat.evaluate('BTC_EUR', down).target == 1
    assert strat.evaluate('BTC_EUR', up.iloc[:100]) is None   # RSI noch nicht eingeschwungen


def test_rsi_haelt_richtung_zwischen_den_schwellen():
    # Erst Absturz (RSI < 30 → long), dann Seitwärts: bleibt long, bis RSI > 70
    close = pd.Series(np.r_[np.linspace(200, 100, 60), 100 + np.sin(np.arange(200)) * 0.5])
    sig = rsi_swing(close, 14, 30, 70)
    assert sig.iloc[59] == 1 and sig.iloc[-1] == 1


# --- Swing-3: EMA mit Puffer und Tagesfilter ---

def _frame4h(close, start='2024-01-01'):
    close = pd.Series(close, index=pd.date_range(start, periods=len(close), freq='4h'), dtype=float)
    return pd.DataFrame({'high': close * 1.01, 'low': close * 0.99, 'close': close})


def test_puffer_haelt_richtung_bis_der_abstand_reicht():
    rng = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 800))))
    plain = ema_direction(close, 20, 50)
    band = ema_band_direction(close, 20, 50, 0.01)
    assert set(band.unique()) <= {1, -1}
    assert (band.diff() != 0).sum() < (plain.diff() != 0).sum()   # weniger Wechsel
    # Ohne Puffer identisch mit der Basisregel
    assert (ema_band_direction(close, 20, 50, 0.0) == plain).all()
    # Kein Blick in die Zukunft
    for t in (300, 500, 799):
        assert ema_band_direction(close.iloc[:t + 1], 20, 50, 0.01).iloc[-1] == band.iloc[t]


def test_grosser_zeitrahmen_nur_abgeschlossene_kerzen():
    days = pd.Series([1, -1, 1], index=pd.date_range('2024-01-01', periods=3, freq='D'))
    idx = pd.date_range('2024-01-01', periods=18, freq='4h')
    got = higher_tf_direction(days, pd.Timedelta('1D'), idx, pd.Timedelta('4h'))
    # Die 4h-Kerzen am 01.01. schließen vor dem Tagesschluss — bis auf die letzte (20:00, schließt 24:00)
    assert list(got.iloc[:5]) == [0] * 5
    assert got.iloc[5] == 1                       # 01.01. 20:00–24:00: Tageskerze 01.01. ist zu
    assert list(got.iloc[6:11]) == [1] * 5
    assert got.iloc[11] == -1                     # 02.01. 20:00: Tageskerze 02.01. ist zu


def test_tagesfilter_geht_bei_widerspruch_raus():
    strat = DailyTrendStrategy({'rule': 'ema', 'ema_band': 0.01, 'trend_timeframe': '1d'})
    assert 'Puffer' in strat.label and '1d' in strat.label
    up4h = _frame4h(np.linspace(100, 200, 300))
    down4h = _frame4h(np.linspace(200, 100, 300))
    # Tageskerzen enden vor der letzten 4h-Kerze
    up_d = _frame(np.linspace(50, 100, 200))
    up_d.index = pd.date_range(end=up4h.index[-1] - pd.Timedelta('1D'), periods=200, freq='D')
    down_d = _frame(np.linspace(100, 50, 200))
    down_d.index = up_d.index
    assert strat.evaluate('BTC_EUR', up4h, up_d).target == 1
    assert strat.evaluate('BTC_EUR', down4h, down_d).target == -1
    vote = strat.evaluate('BTC_EUR', down4h, up_d)
    assert vote.target == 0 and 'draußen' in vote.describe()
    # Ohne Tageskerzen keine Entscheidung (statt blind zu handeln)
    assert strat.evaluate('ETH_EUR', up4h) is None
    assert strat.evaluate('BTC_EUR', up4h, up_d.iloc[:100]) is None


def test_tagesfilter_schliesst_position(make_bot):
    bot = make_bot({'general': {'start_capital': 1000},
                    'exchange_rules': {'spot_only': False},
                    'strategies': {'daily_trend': {'enabled': True, 'rule': 'ema', 'ema_band': 0.01,
                                                   'trend_timeframe': '1d'}},
                    'risk': {'max_concurrent_positions': 4}})
    down4h = _frame4h(np.linspace(200, 100, 300))
    down_d = _frame(np.linspace(100, 50, 200))
    down_d.index = pd.date_range(end=down4h.index[-1] - pd.Timedelta('1D'), periods=200, freq='D')
    up_d = _frame(np.linspace(50, 100, 200))
    up_d.index = down_d.index

    async def fetch(symbol):
        return down4h
    bot.daily_trend.fetch_daily = fetch
    bot.daily_trend.last_trend['BTC_EUR'] = down_d
    run(bot._daily_trend_step('BTC_EUR', {}))
    assert bot.portfolio.positions['BTC_EUR'].side == 'short'
    bot.daily_trend.last_trend['BTC_EUR'] = up_d          # Tagestrend dreht dagegen
    run(bot._daily_trend_step('BTC_EUR', {}))
    assert 'BTC_EUR' not in bot.portfolio.positions


# --- Konter-1: Gegenbewegung ---

def _closes15(values):
    return pd.Series(values, index=pd.date_range('2024-01-01', periods=len(values), freq='15min'), dtype=float)


def test_gegenbewegung_kauft_nach_absturz_und_verkauft_bei_halber_erholung():
    # flach, dann −5 % binnen einer Stunde, dann Erholung um 2 %
    close = _closes15([100] * 10 + [99, 98, 96.5, 95] + [95.5, 96, 96.8, 97.0, 97.5])
    s = snapback_state(close, 0.04, 24, 4, long_only=True)
    entry = 13                                       # 95 = −5 % gegenüber 100 vor 4 Kerzen
    assert s.iloc[entry - 1] == 0 and s.iloc[entry] == 1
    assert s.iloc[entry + 3] == 1                    # 96,8 < 95 · 1,02 = 96,9
    assert s.iloc[entry + 4] == 0                    # 97,0 >= 96,9 → raus


def test_gegenbewegung_zeitstopp_und_kein_neuer_einstieg_ohne_neues_ueberschreiten():
    close = _closes15([100] * 10 + [95] + [94.9] * 40)
    s = snapback_state(close, 0.04, 24, 4, long_only=True)
    assert s.iloc[10] == 1
    assert s.iloc[10 + 23] == 1 and s.iloc[10 + 24] == 0     # nach 6 h raus
    assert (s.iloc[10 + 24:] == 0).all()


def test_gegenbewegung_nur_long_shortet_nie_und_ohne_blick_in_die_zukunft():
    rng = np.random.default_rng(3)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.012, 3000))),
                      index=pd.date_range('2024-01-01', periods=3000, freq='15min'))
    full = snapback_state(close, 0.04, 24, 4, long_only=True)
    assert set(full.unique()) <= {0, 1} and full.sum() > 0
    both = snapback_state(close, 0.04, 24, 4)
    assert (both == -1).any()
    for t in (500, 1500, 2999):
        assert snapback_state(close.iloc[:t + 1], 0.04, 24, 4, long_only=True).iloc[-1] == full.iloc[t]


def test_snapback_evaluate_und_label():
    strat = DailyTrendStrategy({'rule': 'snapback', 'snap_threshold': 0.04, 'snap_hold_hours': 6})
    assert strat.timeframe == '15m' and strat.bars_per_hour == 4 and strat.hold_bars == 24
    assert 'nur long' in strat.label
    close = [100] * 60 + [99, 98, 96.5, 95]
    idx = pd.date_range('2024-01-01', periods=len(close), freq='15min')
    df = pd.DataFrame({'high': close, 'low': close, 'close': close}, index=idx, dtype=float)
    vote = strat.evaluate('BTC_EUR', df)
    assert vote.target == 1 and '−5.0%' not in vote.describe() and '-5.0%' in vote.describe()
    assert strat.evaluate('BTC_EUR', df.iloc[:20]) is None
