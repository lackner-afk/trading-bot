"""
"Panda Pro"-Dashboard — kleiner Webserver im Bot-Prozess.

Läuft als weiterer async Loop in main.py und liest den Live-Zustand direkt aus
dem Bot (Portfolio, Risk-Manager, Feed). Der Verlauf kommt aus trades.db.

Endpoints:
    GET  /               Dashboard (statisches HTML)
    GET  /api/state      Kompletter Zustand als JSON (?range=1T|1W|1M|1J|Max)
    POST /api/pause      {"paused": true|false} — neue Einstiege an/aus

Weitere Bots (DASHBOARD_PEERS, z. B. "trend|Trend-1|http://trend:8080") zeigt
dieses Dashboard über ?bot=<key> mit an: /api/state und /api/pause werden dann
an das Dashboard des anderen Bots weitergereicht, mit derselben Anmeldung.
So reicht eine Adresse (bot.silvertoast.at) für alle Bots.

Sicherheit: Standardmäßig nur auf 127.0.0.1. Wer den Server im Netz öffnet
(host: 0.0.0.0), MUSS DASHBOARD_PASSWORD oder DASHBOARD_TOKEN setzen, sonst
startet er nicht. Mit DASHBOARD_PASSWORD fragt der Browser per Basic-Auth nach
Benutzer und Passwort — das schützt auch die Seite selbst, nicht nur /api/.
Auf dem VPS (Docker) setzt DASHBOARD_HOST=0.0.0.0 die Adresse; nach außen geht
es nur über nginx mit TLS.
"""

import asyncio
import base64
import hmac
import logging
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from aiohttp import ClientSession, ClientTimeout, web

from dashboard.store import (DashboardStore, coin_name, coin_of, strategy_name,
                             window_start)

if TYPE_CHECKING:
    from main import TradingBot

STATIC_DIR = Path(__file__).parent / 'static'
STATE_DIR = Path(os.environ.get('BOT_STATE_DIR', '.'))
LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}
MAX_CHART_POINTS = 240


# ---------------------------------------------------------------------------
# Reine Rechenfunktionen (ohne Bot-Abhängigkeit, damit testbar)
# ---------------------------------------------------------------------------

def risk_score(daily_drawdown: float, max_daily_drawdown: float,
               open_positions: int, max_positions: int,
               locked_margin: float, equity: float,
               consecutive_losses: int) -> int:
    """
    Risiko-Wert 0–100 für die Tacho-Anzeige.

    Gewichtung:
        50 %  Ausnutzung des Tages-Drawdown-Limits
        20 %  belegte Positions-Slots
        20 %  gebundene Margin im Verhältnis zur Equity
        10 %  Verlustserie (3 Verluste = Cooldown-Schwelle)
    """
    def clamp(x: float) -> float:
        return max(0.0, min(1.0, x))

    dd = clamp(daily_drawdown / max_daily_drawdown) if max_daily_drawdown > 0 else 0.0
    slots = clamp(open_positions / max_positions) if max_positions > 0 else 0.0
    margin = clamp(locked_margin / equity) if equity > 0 else 1.0
    streak = clamp(consecutive_losses / 3)
    return round(100 * (0.5 * dd + 0.2 * slots + 0.2 * margin + 0.1 * streak))


def risk_label(score: int) -> str:
    if score < 25:
        return 'Niedrig'
    if score < 50:
        return 'Niedrig bis moderat'
    if score < 75:
        return 'Erhöht'
    return 'Hoch'


def max_drawdown(values: List[float]) -> float:
    """Größter Rückgang vom Hoch zum Tief, als Anteil (0.026 = 2,6 %)."""
    peak, worst = None, 0.0
    for v in values:
        if peak is None or v > peak:
            peak = v
        if peak and peak > 0:
            worst = max(worst, (peak - v) / peak)
    return worst


def downsample(points: List[Tuple[datetime, float]], limit: int = MAX_CHART_POINTS
               ) -> List[Tuple[datetime, float]]:
    """Dünnt die Kurve gleichmäßig aus, erster und letzter Punkt bleiben."""
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    return [points[round(i * step)] for i in range(limit)]


def parse_peers(raw: str) -> Dict[str, Dict[str, str]]:
    """'trend|Trend-1|http://trend:8080,…' → {'trend': {'name': …, 'url': …}}"""
    peers = {}
    for item in filter(None, (x.strip() for x in raw.split(','))):
        parts = [x.strip() for x in item.split('|')]
        if len(parts) != 3 or not all(parts):
            logging.getLogger('Dashboard').warning(f"DASHBOARD_PEERS: Eintrag '{item}' ignoriert "
                                                   "(erwartet key|Name|URL)")
            continue
        key, name, url = parts
        peers[key] = {'name': name, 'url': url.rstrip('/')}
    return peers


def recorder_stats(path: Path) -> Optional[Dict]:
    """Stand des Datensammlers (tools/data_recorder.py) — nur lesend geöffnet."""
    if not path.exists():
        return None
    try:
        conn = sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=2)
        try:
            n, lo, hi = conn.execute('SELECT COUNT(*), MIN(ts), MAX(ts) FROM orderbook').fetchone()
            flow = conn.execute('SELECT COUNT(*) FROM flow').fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error as e:
        return {'error': str(e)}
    return {
        'orderbook_rows': n,
        'flow_rows': flow,
        'first': datetime.fromtimestamp(lo).isoformat(timespec='seconds') if lo else None,
        'last': datetime.fromtimestamp(hi).isoformat(timespec='seconds') if hi else None,
        'days': round((hi - lo) / 86400, 2) if lo and hi else 0.0,
        'size_mb': round(path.stat().st_size / 1e6, 1),
    }


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

class DashboardServer:
    """Webserver + Snapshot-Loop für das Dashboard."""

    def __init__(self, bot: 'TradingBot', store: DashboardStore, config: Dict):
        self.bot = bot
        self.store = store
        self.config = config
        self.logger = logging.getLogger('Dashboard')

        self.host: str = os.getenv('DASHBOARD_HOST') or config.get('host', '127.0.0.1')
        self.port: int = int(config.get('port', 8080))
        self.bot_name: str = config.get('bot_name', 'Panda-9')
        self.initials: str = config.get('initials', '')
        self.snapshot_seconds: int = int(config.get('snapshot_minutes', 5)) * 60
        self.token: str = os.getenv('DASHBOARD_TOKEN', '')
        self.user: str = os.getenv('DASHBOARD_USER', 'nici')
        self.password: str = os.getenv('DASHBOARD_PASSWORD', '')
        self.peers: Dict[str, Dict[str, str]] = parse_peers(os.getenv('DASHBOARD_PEERS', ''))
        self._peer_session: Optional[ClientSession] = None

    # ----------------------------------------------------------------- Ablauf

    async def run(self):
        """Startet den Server und schreibt regelmäßig Equity-Snapshots."""
        if self.password and len(self.password) < 12:
            self.logger.error("DASHBOARD_PASSWORD ist kürzer als 12 Zeichen — Dashboard NICHT gestartet.")
            return
        if self.host not in LOOPBACK_HOSTS and not (self.token or self.password):
            self.logger.error(
                f"Dashboard soll auf {self.host} lauschen, aber weder DASHBOARD_PASSWORD noch "
                "DASHBOARD_TOKEN ist gesetzt — aus Sicherheitsgründen NICHT gestartet. "
                "Zugang setzen oder host: 127.0.0.1 verwenden."
            )
            return

        app = web.Application(middlewares=[self._auth_middleware])
        app.router.add_get('/', self._handle_index)
        app.router.add_get('/api/state', self._handle_state)
        app.router.add_post('/api/pause', self._handle_pause)
        app.router.add_get('/health', self._handle_health)

        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        try:
            await site.start()
        except OSError as e:
            self.logger.error(f"Dashboard konnte Port {self.port} nicht öffnen: {e} — läuft ohne Dashboard weiter.")
            await runner.cleanup()
            return

        self.logger.info(f"Dashboard läuft auf http://{self.host}:{self.port}")
        try:
            while self.bot.running:
                await self._snapshot()
                await asyncio.sleep(self.snapshot_seconds)
        finally:
            await runner.cleanup()
            if self._peer_session is not None:
                await self._peer_session.close()
            self.logger.info("Dashboard gestoppt.")

    async def _snapshot(self):
        p = self.bot.portfolio
        await asyncio.to_thread(self.store.add_snapshot, p.equity, p.balance)

    # ------------------------------------------------------------- Sicherheit

    @web.middleware
    async def _auth_middleware(self, request: web.Request, handler):
        if request.path == '/health':
            return await handler(request)
        if self.password and not self._basic_auth_ok(request):
            await asyncio.sleep(1)  # Bremse gegen Durchprobieren
            return web.Response(status=401, text='Anmeldung nötig', headers={
                'WWW-Authenticate': 'Basic realm="Panda Pro", charset="UTF-8"'})
        if request.path.startswith('/api/'):
            if self.token and not self.password:
                given = request.headers.get('X-Dashboard-Token') or request.query.get('token', '')
                if not hmac.compare_digest(given, self.token):
                    return web.json_response({'error': 'Token fehlt oder falsch'}, status=401)
            if request.method == 'POST':
                # Fremde Webseiten dürfen den Bot nicht per Browser fernsteuern.
                origin = request.headers.get('Origin')
                if origin and urlparse(origin).netloc != request.host:
                    return web.json_response({'error': 'Fremder Ursprung'}, status=403)
                if request.content_type != 'application/json':
                    return web.json_response({'error': 'JSON erwartet'}, status=415)
        return await handler(request)

    def _basic_auth_ok(self, request: web.Request) -> bool:
        header = request.headers.get('Authorization', '')
        if not header.startswith('Basic '):
            return False
        try:
            user, _, pw = base64.b64decode(header[6:]).decode('utf-8').partition(':')
        except Exception:
            return False
        # Beide Teile zeitkonstant prüfen, damit die Laufzeit nichts verrät
        ok_user = hmac.compare_digest(user.encode(), self.user.encode())
        ok_pw = hmac.compare_digest(pw.encode(), self.password.encode())
        return ok_user and ok_pw

    # --------------------------------------------------------------- Handler

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.Response(text='ok')

    async def _handle_index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(STATIC_DIR / 'index.html')

    async def _handle_state(self, request: web.Request) -> web.Response:
        range_key = request.query.get('range', '1W')
        key = request.query.get('bot', '')
        if key:
            if key not in self.peers:
                return web.json_response({'error': f"Unbekannter Bot '{key}'"}, status=404)
            status, state = await self._peer_call(key, request, 'GET', '/api/state',
                                                  params={'range': range_key})
            if status != 200:
                return web.json_response(state, status=status)
        else:
            state = await self.build_state(range_key)
        state['bots'] = self._bot_list()
        state['current_bot'] = key
        return web.json_response(state)

    async def _handle_pause(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({'error': 'Ungültiges JSON'}, status=400)
        paused = body.get('paused')
        if not isinstance(paused, bool):
            return web.json_response({'error': "'paused' muss true oder false sein"}, status=400)
        key = request.query.get('bot', '')
        if key:
            if key not in self.peers:
                return web.json_response({'error': f"Unbekannter Bot '{key}'"}, status=404)
            status, result = await self._peer_call(key, request, 'POST', '/api/pause',
                                                   json={'paused': paused})
            return web.json_response(result, status=status)
        await self.bot.set_trading_paused(paused, source='Dashboard')
        return web.json_response({'paused': self.bot.trading_paused})

    # ------------------------------------------------------------ Andere Bots

    def _bot_list(self) -> List[Dict[str, str]]:
        return [{'key': '', 'name': self.bot_name}] + \
               [{'key': k, 'name': p['name']} for k, p in self.peers.items()]

    async def _peer_call(self, key: str, request: web.Request, method: str, path: str,
                         **kwargs) -> Tuple[int, Dict]:
        """Anfrage an das Dashboard eines anderen Bots weiterreichen.

        Die eigene Anmeldung ist schon geprüft; weitergegeben wird derselbe
        Authorization-Header — beide Bots lesen dieselbe dashboard.env.
        """
        if self._peer_session is None:
            self._peer_session = ClientSession(timeout=ClientTimeout(total=10))
        headers = {}
        if 'Authorization' in request.headers:
            headers['Authorization'] = request.headers['Authorization']
        try:
            async with self._peer_session.request(method, self.peers[key]['url'] + path,
                                                  headers=headers, **kwargs) as resp:
                return resp.status, await resp.json(content_type=None)
        except Exception as e:
            self.logger.warning(f"Bot '{key}' nicht erreichbar: {e!r}")
            return 502, {'error': f"{self.peers[key]['name']} ist nicht erreichbar"}

    # ----------------------------------------------------------------- Zustand

    async def build_state(self, range_key: str) -> Dict:
        bot = self.bot
        p = bot.portfolio
        rm = bot.risk_manager
        now = datetime.now()

        positions = list(p.positions.values())
        locked_margin = sum(pos.size / pos.leverage for pos in positions)
        daily_dd = max(0.0, p.get_daily_drawdown())

        # Verlauf & Kennzahlen aus der DB
        since = window_start(range_key, now)
        series = await asyncio.to_thread(self.store.get_equity_series, since)
        if since is not None and series and series[0][0] < since:
            # Stand vor dem Fenster an den Fensteranfang setzen, damit die
            # Kurve links bündig beginnt.
            series[0] = (since, series[0][1])
        series.append((now, p.equity))
        series_30d = await asyncio.to_thread(self.store.get_equity_series, now - timedelta(days=30))
        first_ts = await asyncio.to_thread(self.store.get_first_timestamp)
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        trades_today = await asyncio.to_thread(self.store.count_trades_since, today)
        strat_stats = await asyncio.to_thread(self.store.get_trade_stats, now - timedelta(days=30))
        events = await asyncio.to_thread(self.store.get_events, 50)
        recorder = await asyncio.to_thread(recorder_stats, STATE_DIR / 'market_data.db')

        start_value = series[0][1] if series else p.equity
        change = p.equity - start_value
        change_pct = change / start_value if start_value > 0 else 0.0

        score = risk_score(daily_dd, rm.max_daily_drawdown, len(positions),
                           rm.max_concurrent_positions, locked_margin, p.equity,
                           p.consecutive_losses)
        without_sl = sum(1 for pos in positions if not pos.stop_loss)

        return {
            'generated_at': now.isoformat(timespec='seconds'),
            'bot': {
                'name': self.bot_name,
                'initials': self.initials,
                'mode': 'live' if bot.is_live else 'paper',
                'shadow': bool(bot.config.get('general', {}).get('shadow_mode', True)) if bot.is_live else False,
                'paused': bot.trading_paused,
                'status': self._status_text(),
                'insight': self._insight(daily_dd, len(positions), locked_margin),
            },
            'equity': {
                'value': p.equity,
                'balance': p.balance,
                'change': change,
                'change_pct': change_pct,
                'range': range_key,
                'series': [[t.isoformat(timespec='seconds'), round(v, 2)] for t, v in downsample(series)],
            },
            'stats': {
                'trades_today': trades_today,
                'win_rate': p.get_win_rate(),
                'total_trades': p.win_count + p.loss_count,
                'max_drawdown_30d': max_drawdown([v for _, v in series_30d] + [p.equity]),
                'running_since': first_ts.isoformat(timespec='seconds') if first_ts else None,
            },
            'allocation': self._allocation(positions),
            'strategies': self._strategies(strat_stats),
            'risk': {
                'score': score,
                'label': risk_label(score),
                'daily_drawdown': daily_dd,
                'daily_drawdown_limit': rm.max_daily_drawdown,
                'open_positions': len(positions),
                'max_positions': rm.max_concurrent_positions,
                'positions_without_sl': without_sl,
            },
            'activity': [
                {
                    'ts': e.timestamp.isoformat(timespec='seconds'),
                    'kind': e.kind,
                    'coin': coin_of(e.symbol),
                    'title': e.title,
                    'subtitle': e.subtitle,
                    'amount': e.amount,
                }
                for e in events
            ],
            'settings': self._settings(),
            'signals': self._signals(),
            'recorder': recorder,
        }

    def _signals(self) -> Dict:
        """Wie nah jeder Coin am nächsten Signal ist — auch abgelehnte Scores."""
        bot = self.bot
        if getattr(bot, 'daily_trend', None) is not None:
            return self._daily_signals()
        cfg = bot.config.get('strategies', {}).get('confluence', {})
        strategy = getattr(bot, 'confluence_strategy', None)
        evals = dict(strategy.aggregator.last_eval) if strategy is not None else {}
        now = datetime.now()
        coins = []
        for symbol, ev in sorted(evals.items()):
            blocked = bot._confluence_loss_block.get(symbol)
            coins.append({
                'symbol': symbol,
                'coin': coin_of(symbol),
                'price': bot.crypto_feed.get_price(symbol),
                'score': ev['score'],
                'decision': ev['decision'],
                'time': ev['time'],
                'regime': bot._symbol_regime.get(symbol),
                'market': self._market_info(symbol),
                'blocked_until': blocked.isoformat(timespec='seconds') if blocked and blocked > now else None,
            })
        last_cycle = getattr(bot, '_last_cycle_at', None)
        return {
            'threshold': cfg.get('min_confluence_score'),
            'tp_atr': cfg.get('tp_atr_multiplier'),
            'sl_atr': cfg.get('sl_atr_multiplier'),
            'feed': type(bot.crypto_feed).__name__,
            'last_cycle': last_cycle.isoformat(timespec='seconds') if last_cycle else None,
            'coins': coins,
        }

    def _daily_signals(self) -> Dict:
        """Tages-Trendfilter: Stimmen je Coin (x von 5 Regeln) statt Confluence-Score.
        Donchian: Lage des Schlusskurses im Kanal (0 = Tief, 1 = Ausbruchs-Hoch)."""
        bot = self.bot
        strategy = bot.daily_trend
        donchian = strategy.rule == 'donchian'
        ema = strategy.rule == 'ema'
        rsi = strategy.rule == 'rsi'
        rotation = strategy.rule == 'rotation'
        coins = []
        for symbol, v in sorted(strategy.last_votes.items()):
            spread = None
            if rotation:
                # Balken = Platz in der Rangliste: 1 = stärkste Coin, 0 = schwächste
                score = 1 - (v.rank - 1) / max(1, v.of - 1)
            elif rsi:
                # Balken = RSI 0–100; Striche bei rsi_low/rsi_high zeigt die Fußzeile
                score = min(1.0, max(0.0, (v.rsi or 0.0) / 100))
            elif ema:
                # Abstand schnelle zu langsamer EMA; ±5 % füllen den Balken, 0,5 = Wende
                spread = (v.ema_fast / v.ema_slow - 1) if v.ema_slow else 0.0
                score = min(1.0, max(0.0, 0.5 + spread * 10))
            elif donchian:
                span = (v.upper - v.lower) or 1.0
                score = min(1.0, max(0.0, (v.close - v.lower) / span))
            else:
                score = v.votes / 5
            coins.append({
                'symbol': symbol,
                'coin': coin_of(symbol),
                'price': bot.crypto_feed.get_price(symbol),
                'score': score,
                'decision': v.describe(),
                'hold': v.hold,
                'direction': v.direction,
                'spread': spread,
                'rsi': v.rsi,
                'ret': v.ret,
                'rank': v.rank,
                'upper': v.upper,
                'time': v.candle_date.isoformat(timespec='seconds'),
                'regime': None,
                'market': self._market_info(symbol),
                'blocked_until': None,
            })
        last_cycle = getattr(bot, '_last_cycle_at', None)
        return {
            'threshold': strategy.rsi_high / 100 if rsi else 0.5 if ema or rotation else 1.0 if donchian else strategy.min_votes / 5,
            'scale_min': 0.0,
            'kind': 'rotation' if rotation else 'rsi' if rsi else 'ema' if ema else 'donchian' if donchian else 'daily_trend',
            'entry_days': strategy.entry_days,
            'exit_days': strategy.exit_days,
            'ema_fast': strategy.ema_fast,
            'ema_slow': strategy.ema_slow,
            'timeframe': strategy.timeframe,
            'rsi_period': strategy.rsi_period,
            'rsi_low': strategy.rsi_low,
            'rsi_high': strategy.rsi_high,
            'rot_lookback': strategy.rot_lookback,
            'rot_n': strategy.rot_n,
            'rot_sign_filter': strategy.rot_sign_filter,
            'feed': type(bot.crypto_feed).__name__,
            'last_cycle': last_cycle.isoformat(timespec='seconds') if last_cycle else None,
            'coins': coins,
        }

    def _market_info(self, symbol: str) -> Optional[Dict]:
        m = getattr(self.bot, '_market_conditions', {}).get(symbol)
        if m is None:
            return None
        c = m.characteristics or {}
        return {
            'regime': m.name,
            'vol_level': c.get('volatility_level'),
            'vol_ratio': c.get('vol_ratio'),
            'efficiency': c.get('efficiency'),
            'direction': c.get('direction'),
        }

    def _status_text(self) -> str:
        bot = self.bot
        if bot.trading_paused:
            return 'Pausiert · nur Exits aktiv'
        if bot._prices_stale:
            return 'Wartet auf frische Kurse'
        cooldown = bot.risk_manager.cooldown_until
        if cooldown and datetime.now() < cooldown:
            return f'Cooldown bis {cooldown:%H:%M}'
        return 'Aktiv · handelt autonom'

    def _insight(self, daily_dd: float, n_positions: int, locked_margin: float) -> str:
        """Ein Satz, der erklärt, was gerade los ist — wichtigstes zuerst."""
        bot = self.bot
        rm = bot.risk_manager
        if bot.trading_paused:
            return (f"{self.bot_name} ist pausiert und eröffnet keine neuen Positionen. "
                    "Offene Positionen werden weiter per Stop-Loss und Take-Profit überwacht.")
        if bot._prices_stale:
            return "Der Kurs-Feed liefert gerade keine frischen Preise. Bis er wieder da ist, ruht der Handel."
        if daily_dd >= rm.max_daily_drawdown * 0.5:
            return (f"Heute liegt der Drawdown bei {daily_dd:.1%} — das Tageslimit ist "
                    f"{rm.max_daily_drawdown:.0%}. Ab dort schließt {self.bot_name} alle Positionen.")
        cooldown = rm.cooldown_until
        if cooldown and datetime.now() < cooldown:
            return f"Nach mehreren Verlusten in Folge macht {self.bot_name} bis {cooldown:%H:%M} Pause."

        # Ehrliche Marktlage aus MarketConditions (häufigstes Regime über die Coins),
        # nicht das Bot-interne Etikett — das steht fast immer auf low_vol_chop.
        market = [m.name for m in getattr(bot, '_market_conditions', {}).values()]
        regime = max(set(market), key=market.count) if market else None
        regime_texts = {
            'high_vol_event': "Sehr hohe Volatilität erkannt. Die Positionsgrößen werden automatisch reduziert.",
            'event_driven': "Ein Makro-Event steht an (z. B. Zinsentscheid). Der Bot handelt mit weniger Risiko.",
            'low_vol_chop': "Der Markt ist sehr ruhig und seitwärts. Es sind kaum Signale zu erwarten.",
            'trending': "Der Markt ist in einem klaren Trend. Gute Bedingungen für Rücksetzer-Käufe.",
            'ranging': "Der Markt pendelt in einer Spanne. Der Bot achtet auf Extreme.",
        }
        if regime in regime_texts:
            return regime_texts[regime]

        equity = bot.portfolio.equity
        free = (1 - locked_margin / equity) if equity > 0 else 1.0
        if n_positions == 0:
            return f"Keine offenen Positionen — {self.bot_name} wartet auf ein sauberes Signal."
        return f"{n_positions} offene Position{'en' if n_positions != 1 else ''}, {free:.0%} des Kapitals frei."

    def _allocation(self, positions) -> List[Dict]:
        items = []
        for pos in positions:
            value = pos.size / pos.leverage + pos.unrealized_pnl
            items.append({
                'coin': coin_of(pos.symbol),
                'name': coin_name(pos.symbol),
                'side': pos.side,
                'value': max(0.0, value),
                'pnl': pos.unrealized_pnl,
            })
        items.append({
            'coin': 'EUR',
            'name': 'EUR (Reserve)',
            'side': None,
            'value': max(0.0, self.bot.portfolio.balance),
            'pnl': 0.0,
        })
        total = sum(i['value'] for i in items) or 1.0
        for i in items:
            i['share'] = i['value'] / total
        return items

    def _strategies(self, stats: List[Tuple[str, int, int, float]]) -> List[Dict]:
        cfg = self.bot.config.get('strategies', {})
        by_key = {s: (n, w, pnl) for s, n, w, pnl in stats}
        keys = [k for k in ('confluence', 'daily_trend', 'momentum', 'scalper', 'ml')
                if cfg.get(k, {}).get('enabled')]
        keys += [k for k in by_key if k not in keys]
        out = []
        for k in keys:
            n, w, pnl = by_key.get(k, (0, 0, 0.0))
            out.append({
                'key': k,
                'name': self._daily_trend_name(cfg.get(k, {})) if k == 'daily_trend' else strategy_name(k),
                'enabled': bool(cfg.get(k, {}).get('enabled')),
                'trades': n,
                'win_rate': (w / n) if n else None,
                'pnl': pnl,
            })
        return out

    @staticmethod
    def _daily_trend_name(cfg: Dict) -> str:
        rule = cfg.get('rule')
        if rule == 'donchian':
            return 'Donchian-Ausbruch'
        if rule == 'rsi':
            return f"RSI {cfg.get('rsi_period', 14)} gegen den Swing, long/short"
        if rule == 'rotation':
            return f"Rotation {cfg.get('rot_lookback', 28)} Tage, stark gegen schwach, long/short"
        if rule == 'ema':
            return f"EMA {cfg.get('ema_fast', 20)}/{cfg.get('ema_slow', 50)} long/short"
        return strategy_name('daily_trend')

    def _settings(self) -> Dict:
        cfg = self.bot.config
        general = cfg.get('general', {})
        risk = cfg.get('risk', {})
        rm = self.bot.risk_manager
        pairs = list(getattr(self.bot.crypto_feed, 'pairs', []))
        return {
            'mode': general.get('mode', 'paper'),
            'shadow_mode': general.get('shadow_mode', True),
            'start_capital': general.get('start_capital'),
            'base_currency': general.get('base_currency', 'EUR'),
            'pairs': pairs,
            'max_risk_per_trade': rm.max_risk_per_trade,
            'max_daily_drawdown': rm.max_daily_drawdown,
            'max_position_size': risk.get('max_position_size'),
            'max_leverage': rm.max_leverage,
            'max_concurrent_positions': rm.max_concurrent_positions,
            'spot_only': self.bot.spot_only,
            'taker_fee': self.bot.order_engine.fees.get('crypto_taker'),
            'min_orders': {s: self.bot._min_order_amount(s) for s in pairs},
        }
