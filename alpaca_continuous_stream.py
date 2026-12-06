import os
import time
import logging
from datetime import datetime
import pytz
import pandas as pd
import numpy as np
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.live import StockDataStream, CryptoDataStream

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ==============================================================================
# CONFIGURATION & CLIENT INITIALIZATION (PAPER TRADING)
# ==============================================================================
API_KEY = os.environ["ALPACA_API_KEY"]
SECRET_KEY = os.environ["ALPACA_SECRET_KEY"]

trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
stock_data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
crypto_data_client = CryptoHistoricalDataClient(API_KEY, SECRET_KEY)

RISK_PCT_PER_TRADE = 0.035  # 3.5% risk per trade
MAX_CONCURRENT_POSITIONS = 2

IST = pytz.timezone("Asia/Kolkata")

# Asset Universe Definition
CRYPTO_SYMBOLS = ["ETH/USD", "LINK/USD", "ADA/USD", "AVAX/USD", "LTC/USD"]
STOCK_SYMBOLS = ["SPY", "QQQ", "NVDA", "TSLA", "AMD", "COIN", "GLD"]

# ==============================================================================
# CORE STRATEGY & EXECUTION ENGINE
# ==============================================================================
def get_account_equity():
    acct = trading_client.get_account()
    return float(acct.equity), float(acct.buying_power)

def check_existing_positions(symbol: str):
    positions = trading_client.get_all_positions()
    return any(p.symbol == symbol for p in positions)

def evaluate_and_trade(symbol: str, asset_class: str):
    try:
        # 1. Respect concurrent position limits
        positions = trading_client.get_all_positions()
        if len(positions) >= MAX_CONCURRENT_POSITIONS:
            return

        if check_existing_positions(symbol.replace("/", "")):
            return

        equity, buying_power = get_account_equity()
        risk_usd = equity * RISK_PCT_PER_TRADE

        # 2. Pull historical bars to calculate PDH/PDL, Bollinger Bands, and RSI
        if asset_class == "CRYPTO":
            request_params = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Hour,
                limit=100
            )
            bars = crypto_data_client.get_crypto_bars(request_params).df
        else:
            request_params = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Hour,
                limit=100
            )
            bars = stock_data_client.get_stock_bars(request_params).df

        if bars.empty or len(bars) < 30:
            return

        # Flatten multi-index dataframe if necessary
        if isinstance(bars.index, pd.MultiIndex):
            bars = bars.xs(symbol)

        df = bars.copy()
        c = df["close"]
        h = df["high"]
        l = df["low"]

        # Calculate Indicators
        df["ATR"] = np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1)))).ewm(alpha=1/14, adjust=False).mean()
        delta = c.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        df["RSI"] = (100 - (100 / (1 + rs))).fillna(50)
        
        df["BB_MID"] = c.rolling(20).mean()
        df["BB_STD"] = c.rolling(20).std()
        df["BB_UPPER"] = df["BB_MID"] + 2.1 * df["BB_STD"]
        df["BB_LOWER"] = df["BB_MID"] - 2.1 * df["BB_STD"]

        # Estimate Yesterday\'s High / Low from daily resampling
        daily_df = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
        if len(daily_df) < 2:
            return
        PDH = daily_df["high"].iloc[-2]
        PDL = daily_df["low"].iloc[-2]

        # Evaluate the last completed bar
        curr = df.iloc[-2]
        px, hi, lo, atr = float(curr["close"]), float(curr["high"]), float(curr["low"]), float(curr["ATR"])
        bb_up, bb_lo, bb_mid = float(curr["BB_UPPER"]), float(curr["BB_LOWER"]), float(curr["BB_MID"])
        rsi = float(curr["RSI"])

        # ==================== LONG SWEEP TRIGGER ====================
        if lo < PDL and lo < bb_lo and px > PDL and rsi < 33:
            sl = round(lo - 0.9 * atr, 2)
            tp = round(max(bb_mid, px + 1.3 * atr), 2)
            stop_dist = max(px - sl, px * 0.004)
            notional = max(10.0, min(risk_usd / (stop_dist / px), buying_power * 0.45))

            if asset_class == "CRYPTO":
                order_req = MarketOrderRequest(
                    symbol=symbol,
                    notional=round(notional, 2),
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.GTC
                )
                trading_client.submit_order(order_req)
                logging.info(f"🟢 [24/7 CRYPTO LONG] Executed {symbol} | Notional: ${notional:,.2f}")
            else:
                qty = max(1, int(notional / px))
                order_req = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.GTC,
                    order_class=OrderClass.BRACKET,
                    take_profit=TakeProfitRequest(limit_price=tp),
                    stop_loss=StopLossRequest(stop_price=sl)
                )
                trading_client.submit_order(order_req)
                logging.info(f"🟢 [24/7 STOCK BRACKET BUY] Executed {symbol} | Qty: {qty} | SL: ${sl} | TP: ${tp}")

        # ==================== SHORT SWEEP TRIGGER ====================
        elif asset_class == "STOCK" and hi > PDH and hi > bb_up and px < PDH and rsi > 67:
            sl = round(hi + 0.9 * atr, 2)
            tp = round(min(bb_mid, px - 1.3 * atr), 2)
            stop_dist = max(sl - px, px * 0.004)
            notional = max(10.0, min(risk_usd / (stop_dist / px), buying_power * 0.45))
            qty = max(1, int(notional / px))

            order_req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=tp),
                stop_loss=StopLossRequest(stop_price=sl)
            )
            trading_client.submit_order(order_req)
            logging.info(f"🔴 [24/7 STOCK BRACKET SHORT] Executed {symbol} | Qty: {qty} | SL: ${sl} | TP: ${tp}")

    except Exception as e:
        logging.error(f"Error evaluating {symbol}: {e}")

# ==============================================================================
# 24/7 WEBSOCKET EVENT STREAM LOOP
# ==============================================================================
def start_streaming_bot():
    logging.info("🚀 Starting 24/7 Real-Time Alpaca Liquidity-Sweep Bot...")
    
    stock_stream = StockDataStream(API_KEY, SECRET_KEY)
    crypto_stream = CryptoDataStream(API_KEY, SECRET_KEY)

    async def stock_bar_callback(bar):
        logging.info(f"Received 1H Stock Bar for {bar.symbol} at ${bar.close}")
        evaluate_and_trade(bar.symbol, "STOCK")

    async def crypto_bar_callback(bar):
        logging.info(f"Received 1H Crypto Bar for {bar.symbol} at ${bar.close}")
        evaluate_and_trade(bar.symbol, "CRYPTO")

    stock_stream.subscribe_bars(stock_bar_callback, *STOCK_SYMBOLS)
    crypto_stream.subscribe_bars(crypto_bar_callback, *CRYPTO_SYMBOLS)

    print("Listening for live market bars 24/7...")
    stock_stream.run()

if __name__ == "__main__":
    start_streaming_bot()
