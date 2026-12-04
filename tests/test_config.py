"""Welche Coins die beiden Paper-Bots handeln."""
import yaml

import main
from tests.conftest import ROOT


def _load(overlay=None):
    config = yaml.safe_load((ROOT / 'config' / 'settings.yaml').read_text())
    if overlay:
        config = main._deep_merge(config, yaml.safe_load((ROOT / 'config' / overlay).read_text()))
    return config


def test_panda9_handelt_vier_coins_auf_zwei_plaetzen(make_bot):
    bot = make_bot()
    assert bot._pairs == ['BTC_EUR', 'ETH_EUR', 'SOL_EUR', 'XRP_EUR']
    assert bot.risk_manager.max_concurrent_positions == 2


def test_trend1_bleibt_bei_drei_coins():
    config = _load('daily_trend.yaml')
    assert config['strategies']['momentum']['pairs'] == ['BTC_EUR', 'ETH_EUR', 'SOL_EUR']
    assert config['risk']['max_concurrent_positions'] == 3
    assert config['general']['mode'] == 'paper'


def test_alle_drei_bots_starten_mit_1000_euro():
    for overlay in (None, 'daily_trend.yaml', 'ema_4h.yaml', 'rsi_1h.yaml', 'ema_4h_filter.yaml', 'snapback_15m.yaml'):
        config = _load(overlay)
        assert config['general']['start_capital'] == 1000
        assert config['general']['mode'] == 'paper'


def test_nur_swing1_darf_shorten():
    assert _load()['exchange_rules']['spot_only'] is True
    assert _load('daily_trend.yaml')['exchange_rules']['spot_only'] is True
    swing = _load('ema_4h.yaml')
    assert swing['exchange_rules']['spot_only'] is False
    assert swing['risk']['max_leverage'] == 1
    assert swing['strategies']['daily_trend']['rule'] == 'ema'
    assert swing['strategies']['momentum']['pairs'] == ['BTC_EUR', 'ETH_EUR', 'SOL_EUR', 'XRP_EUR']


def test_dockerfile_kopiert_alle_overlays():
    """Swing-1 startete am 24.11.2026 nicht: das Overlay fehlte im Image."""
    dockerfile = (ROOT / 'deploy' / 'vps' / 'Dockerfile').read_text()
    compose = (ROOT / 'deploy' / 'vps' / 'docker-compose.yml').read_text()
    import re
    for overlay in re.findall(r'BOT_CONFIG_OVERLAY:\s*(\S+)', compose):
        assert f'COPY {overlay} {overlay}' in dockerfile


def test_swing2_rsi_long_short():
    swing2 = _load('rsi_1h.yaml')
    assert swing2['exchange_rules']['spot_only'] is False
    assert swing2['risk']['max_leverage'] == 1
    assert swing2['risk']['max_concurrent_positions'] == 4
    dt = swing2['strategies']['daily_trend']
    assert (dt['rule'], dt['timeframe'], dt['rsi_low'], dt['rsi_high']) == ('rsi', '1h', 30, 70)
    assert swing2['strategies']['momentum']['pairs'] == ['BTC_EUR', 'ETH_EUR', 'SOL_EUR', 'XRP_EUR']


def test_swing3_ema_mit_puffer_und_tagesfilter():
    swing3 = _load('ema_4h_filter.yaml')
    assert swing3['exchange_rules']['spot_only'] is False
    assert swing3['risk']['max_leverage'] == 1
    assert swing3['risk']['max_concurrent_positions'] == 4
    dt = swing3['strategies']['daily_trend']
    assert (dt['rule'], dt['timeframe'], dt['ema_band'], dt['trend_timeframe']) == ('ema', '4h', 0.01, '1d')
    assert swing3['dashboard']['bot_name'] == 'Swing-3'


def test_konter1_gegenbewegung_nur_long_mit_spot_regeln():
    konter = _load('snapback_15m.yaml')
    assert konter['exchange_rules']['spot_only'] is True       # echte Fusion-Regeln
    assert konter['risk']['max_concurrent_positions'] == 4
    dt = konter['strategies']['daily_trend']
    assert (dt['rule'], dt['timeframe'], dt['snap_threshold'], dt['snap_hold_hours'], dt['snap_long_only']) \
        == ('snapback', '15m', 0.04, 6, True)
    assert konter['dashboard']['bot_name'] == 'Konter-1'
