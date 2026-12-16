"""Real-time market data over WebSockets.

Two sources share one interface:

* ``replay``  (default, no API key): a local WebSocket server that replays the
  adjusted daily bars as a tick stream (with intraday noise) at a configurable
  speed.  Lets the dashboard and the forecast service be demoed offline.
* ``finnhub``: subscribes to live trades from wss://ws.finnhub.io (free tier,
  needs ``FINNHUB_TOKEN``) and re-broadcasts them in the same JSON format.

    python stream/market_stream.py --source replay --port 8765 --speed 20
    python stream/market_stream.py --source finnhub --port 8765

Message format: {"ticker": "AAPL", "price": 189.3, "ts": "...", "volume": 120}
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import websockets

ROOT = Path(__file__).resolve().parents[1]
CLIENTS: set = set()


async def broadcast(msg: dict) -> None:
    if CLIENTS:
        data = json.dumps(msg)
        await asyncio.gather(*(c.send(data) for c in list(CLIENTS)), return_exceptions=True)


async def handler(ws) -> None:
    CLIENTS.add(ws)
    try:
        await ws.wait_closed()
    finally:
        CLIENTS.discard(ws)


async def replay(tickers: list[str], speed: float, days: int) -> None:
    prices = pd.read_parquet(ROOT / "data" / "raw" / "prices.parquet")
    prices = prices[prices["ticker"].isin(tickers)]
    last = prices.groupby("ticker").tail(days)
    rng = np.random.default_rng(0)
    ticks_per_day = 20
    while True:
        for date, day in last.groupby("date"):
            for k in range(ticks_per_day):
                frac = (k + 1) / ticks_per_day
                for _, r in day.iterrows():
                    path = r["open"] + (r["close"] - r["open"]) * frac
                    noise = rng.normal(0, (r["high"] - r["low"]) * 0.05)
                    px = float(np.clip(path + noise, r["low"], r["high"]))
                    await broadcast({"ticker": r["ticker"], "price": round(px, 4), "volume": int(r["volume"] / ticks_per_day),
                                     "ts": f"{pd.Timestamp(date).date()}T{9 + int(6.5 * frac):02d}:{int(60 * (6.5 * frac % 1)):02d}"})
                await asyncio.sleep(1.0 / speed)


async def finnhub(tickers: list[str]) -> None:
    token = os.environ["FINNHUB_TOKEN"]
    async with websockets.connect(f"wss://ws.finnhub.io?token={token}") as up:
        for t in tickers:
            await up.send(json.dumps({"type": "subscribe", "symbol": t}))
        async for raw in up:
            msg = json.loads(raw)
            for tr in msg.get("data", []) or []:
                await broadcast({"ticker": tr["s"], "price": tr["p"], "volume": tr.get("v", 0),
                                 "ts": datetime.fromtimestamp(tr["t"] / 1000, tz=timezone.utc).isoformat()})


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["replay", "finnhub"], default="replay")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--speed", type=float, default=10.0, help="replay ticks per second")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--tickers", default="AAPL,MSFT,NVDA,AMZN,TSLA,GOOG")
    a = ap.parse_args()
    tickers = a.tickers.split(",")
    async with websockets.serve(handler, "0.0.0.0", a.port):
        print(f"streaming {a.source} on ws://localhost:{a.port}")
        await (replay(tickers, a.speed, a.days) if a.source == "replay" else finnhub(tickers))


if __name__ == "__main__":
    asyncio.run(main())
