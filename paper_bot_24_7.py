import os
import json
import pickle
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

OANDA_TOKEN = os.environ.get("OANDA_TOKEN", "").strip()
OANDA_ACCOUNT_ID = os.environ.get("OANDA_ACCOUNT_ID", "").strip()
OANDA_BASE_URL = "https://api-fxpractice.oanda.com/v3"

INSTRUMENTS = {
    'NASDAQ': 'NAS100_USD',
    'USDJPY': 'USD_JPY',
    'EURUSD': 'EUR_USD',
    'GOLD':   'XAU_USD',
    'BTC':    'BTC_USD'
}

BRAIN_PATH = 'trained_deep_brain.pkl'

class DeepContextualTradingBrain:
    def __init__(self, strategy_names, n_features=6, lr=0.04, mistake_mult=1.75, l2_reg=0.01):
        self.strategies = strategy_names
        self.lr = lr
        self.mistake_mult = mistake_mult
        self.l2_reg = l2_reg
        self.weights = {s: np.zeros(n_features) for s in strategy_names}
        self.weights['Trend_50_150_200'][0] = 0.05
        self.weights['FX_MeanRev_Clock'][0] = 0.05
        self.training_episodes = 0
        self.mistake_patterns = []

    def build_state_vector(self, dt, vix_val, vix_change, mkt_trend_200, atr_ratio, is_nfp):
        return np.array([
            1.0,
            np.clip((vix_val - 18.0) / 10.0, -1.5, 3.0),
            np.clip(vix_change * 5.0, -2.0, 2.0),
            1.0 if mkt_trend_200 > 0 else -1.0,
            np.clip(atr_ratio - 1.0, -0.5, 2.0),
            1.0 if is_nfp else 0.0
        ])

    def predict_allocations(self, state_vec):
        preds = np.array([np.dot(self.weights[s], state_vec) for s in self.strategies])
        if np.max(preds) < -0.002:
            return {s: 0.0 for s in self.strategies}, preds
        exp_p = np.exp(np.clip(preds * 100, -10, 10))
        probs = exp_p / np.sum(exp_p)
        risk_cap = 0.65 if (state_vec[5] > 0.5 or state_vec[1] > 1.0) else 1.15
        return {s: float(p * risk_cap) for s, p in zip(self.strategies, probs)}, preds

    def train_step(self, dt, state_vec, actual_returns, allocs):
        self.training_episodes += 1
        for s in self.strategies:
            r = actual_returns[s]
            if r == 0:
                continue
            pred = np.dot(self.weights[s], state_vec)
            target = r * self.mistake_mult if r < 0 else r
            error = target - pred
            self.weights[s] += self.lr * (error * state_vec - self.l2_reg * self.weights[s])

def oanda_request(endpoint, method="GET", payload=None):
    url = f"{OANDA_BASE_URL}/accounts/{OANDA_ACCOUNT_ID}{endpoint}"
    headers = {
        "Authorization": f"Bearer {OANDA_TOKEN}",
        "Content-Type": "application/json"
    }
    data = json.dumps(payload).encode("utf-8") if payload else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))

def get_oanda_account():
    res = oanda_request("/summary")
    return res["account"]

def close_all_open_trades():
    trades_res = oanda_request("/openTrades")
    realized_pl = 0.0
    for t in trades_res.get("trades", []):
        tid = t["id"]
        close_res = oanda_request(f"/trades/{tid}/close", method="PUT")
        pl = float(close_res.get("orderFillTransaction", {}).get("pl", 0.0))
        realized_pl += pl
        print(f"[CLOSED] {t['instrument']} (ID {tid}) | Realized P&L: ${pl:+.2f}")
    return realized_pl

def place_oanda_market_order(instrument, units, tag="AI_Brain"):
    units_int = int(round(units))
    if units_int == 0:
        return None
    payload = {
        "order": {
            "type": "MARKET",
            "instrument": instrument,
            "units": str(units_int),
            "timeInForce": "FOK",
            "positionFill": "DEFAULT",
            "clientExtensions": {"tag": tag}
        }
    }
    try:
        res = oanda_request("/orders", method="POST", payload=payload)
        fill = res.get("orderFillTransaction", {})
        print(f"[FILLED] {tag} | {instrument} | Units: {units_int} @ {fill.get('price')}")
        return fill
    except Exception as e:
        print(f"[ORDER SKIPPED] {instrument} ({tag}): {e}")
        return None

def get_live_news_shock():
    danger_keywords = ['fed', 'fomc', 'rate hike', 'rate cut', 'inflation', 'cpi', 'powell', 'boj', 'intervention', 'nfp', 'payroll', 'crash']
    queries = ['Federal Reserve FOMC', 'Bank of Japan USD JPY', 'US CPI inflation']
    hits = 0
    for q in queries:
        try:
            url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-US&gl=US&ceid=US:en"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=8) as resp:
                root = ET.fromstring(resp.read())
            for item in root.findall('.//item')[:3]:
                title = (item.find('title').text or '').lower()
                if any(kw in title for kw in danger_keywords):
                    hits += 1
        except Exception:
            pass
    return hits >= 3

def run_oanda_cycle():
    if not OANDA_TOKEN or not OANDA_ACCOUNT_ID:
        raise RuntimeError("Missing OANDA_TOKEN or OANDA_ACCOUNT_ID in GitHub Secrets!")

    acc = get_oanda_account()
    equity = float(acc["NAV"])
    print(f"Connected to OANDA Practice #{OANDA_ACCOUNT_ID} | NAV: ${equity:,.2f}")

    if os.path.exists(BRAIN_PATH):
        with open(BRAIN_PATH, 'rb') as f:
            brain = pickle.load(f)
    else:
        brain = DeepContextualTradingBrain(['Trend_50_150_200', 'FX_MeanRev_Clock', 'Gold_SafeHaven', 'Crypto_Momentum'])

    tickers = {'SP500': '^GSPC', 'NASDAQ': '^NDX', 'USDJPY': 'JPY=X', 'GOLD': 'GC=F', 'BTC': 'BTC-USD', 'VIX': '^VIX'}
    data = {k: yf.download(v, period="1y", interval="1d", progress=False) for k, v in tickers.items()}
    for k, df in data.items():
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    now_utc = datetime.now(timezone.utc)
    is_news = get_live_news_shock() or (now_utc.weekday() == 4 and 1 <= now_utc.day <= 7)

    sp_c = data['SP500']['Close']
    sp_sma200 = sp_c.rolling(200).mean().iloc[-1]
    sp_atr = (data['SP500']['High'] - data['SP500']['Low']).rolling(14).mean()
    atr_ratio = float(sp_atr.iloc[-1] / sp_atr.rolling(60).mean().iloc[-1])
    vix_val = float(data['VIX']['Close'].iloc[-1])
    vix_chg = float(data['VIX']['Close'].pct_change().iloc[-1])

    state = brain.build_state_vector(pd.Timestamp(now_utc), vix_val, vix_chg, float(sp_c.iloc[-1] - sp_sma200), atr_ratio, is_news)
    allocs, _ = brain.predict_allocations(state)

    realized_pl = close_all_open_trades()
    if realized_pl != 0:
        r_daily = {
            'Trend_50_150_200': float(data['NASDAQ']['Close'].pct_change().iloc[-1]),
            'FX_MeanRev_Clock': float(data['USDJPY']['Close'].pct_change().iloc[-1]),
            'Gold_SafeHaven':   float(data['GOLD']['Close'].pct_change().iloc[-1]),
            'Crypto_Momentum':  float(data['BTC']['Close'].pct_change().iloc[-1])
        }
        brain.train_step(pd.Timestamp(now_utc), state, r_daily, allocs)

    with open(BRAIN_PATH, 'wb') as f:
        pickle.dump(brain, f)

    acc = get_oanda_account()
    nav = float(acc["NAV"])

    c_ndx = data['NASDAQ']['Close']
    w_tr = sum((c_ndx.iloc[-1] > c_ndx.rolling(p).mean().iloc[-1]) for p in [50, 150, 200]) / 3.0
    usd_trend = nav * allocs['Trend_50_150_200'] * w_tr
    if usd_trend > 100:
        place_oanda_market_order(INSTRUMENTS['NASDAQ'], usd_trend / float(c_ndx.iloc[-1]), tag="Brain_Trend")

    j_last = data['USDJPY'].iloc[-1]
    j_pos = (j_last['Close'] - j_last['Low']) / max(j_last['High'] - j_last['Low'], 1e-6)
    if j_pos <= 0.20 and allocs['FX_MeanRev_Clock'] > 0.05:
        place_oanda_market_order(INSTRUMENTS['USDJPY'], nav * allocs['FX_MeanRev_Clock'], tag="Brain_FX")

    c_gld = data['GOLD']['Close']
    if c_gld.iloc[-1] > c_gld.rolling(50).mean().iloc[-1] and allocs['Gold_SafeHaven'] > 0.05:
        usd_gld = nav * allocs['Gold_SafeHaven']
        place_oanda_market_order(INSTRUMENTS['GOLD'], usd_gld / float(c_gld.iloc[-1]), tag="Brain_Gold")

    c_btc = data['BTC']['Close']
    if c_btc.iloc[-1] > c_btc.rolling(50).mean().iloc[-1] and allocs['Crypto_Momentum'] > 0.05:
        usd_btc = nav * allocs['Crypto_Momentum'] * 0.5
        place_oanda_market_order(INSTRUMENTS['BTC'], usd_btc / float(c_btc.iloc[-1]), tag="Brain_Crypto")

    print(f"Cycle Complete | Active Weights: { {k: round(v*100, 1) for k, v in allocs.items()} } | Episodes: {brain.training_episodes:,}")

if __name__ == "__main__":
    run_oanda_cycle()
