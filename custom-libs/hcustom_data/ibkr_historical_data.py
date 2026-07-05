"""Fetch historical bars from Interactive Brokers via ``ib_insync``.

A single IB connection is cached at module level (``_ib_instance``) and reused
across calls. A running TWS or IB Gateway with the API enabled is required.
"""

from ib_insync import *
import nest_asyncio
import pandas as pd
import numpy as np
from datetime import datetime,timedelta
import os

# ib_insync relies on asyncio; allow it to run inside notebooks / nested loops.
nest_asyncio.apply()

# Module-level singleton so the same IB session is reused between calls.
_ib_instance = None
def start_connection(clientId=1,host='127.0.0.1',port=7497):
    """Open (or reuse) the shared IB connection.

    Args:
        clientId (int): Unique client id for this API session.
        host (str): IB Gateway/TWS host. Defaults to localhost.
        port (int): API port (TWS live 7496 / paper 7497, Gateway 4001/4002).
    """
    global _ib_instance
    if _ib_instance is None:  # First call, create instance
        _ib_instance = IB()
        _ib_instance.connect(host, port, clientId=clientId, timeout=60)
        print("✅ Connected to IB Gateway/TWS")
    elif not _ib_instance.isConnected():  # If disconnected, reconnect
        _ib_instance.connect(host, port, clientId=clientId, timeout=60)
        print("♻️ Reconnected to IB Gateway/TWS")
    else:
        print("🔗 Already connected, reusing the same instance")


def get_historical_data(symbol,bar_size='1 min',duration="2 M",batch_size=1):
    """Download historical bars for a US stock and return them as a DataFrame.

    Args:
        symbol (str): Ticker, routed through SMART in USD.
        bar_size (str): IB bar size string, e.g. ``'1 min'`` or ``'5 mins'``.
        duration (str): IB duration per request, e.g. ``'2 M'`` (2 months).
        batch_size (int): How many back-to-back batches to page through,
            walking the end date backwards to cover a longer history.

    Returns:
        pd.DataFrame: OHLCV bars indexed by date (see :func:`convert_df`).
    """
    contract = Stock(symbol, 'SMART', 'USD')

    all_bars = []
    end = datetime.now()

    for i in range(batch_size):
        # fetch 1 month batch
        bars = _ib_instance.reqHistoricalData(
            contract,
            endDateTime=end,
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow='TRADES',
            useRTH=True,
            formatDate=1
        )
        all_bars.extend(bars)

        # update end date to the earliest bar fetched
        if bars:
            end = bars[0].date

        _ib_instance.sleep(1)  # avoid pacing violations

    result=convert_df(all_bars)
    return result

def convert_df(all_bars):
    """Convert a list of IB bar objects into a normalized OHLCV DataFrame.

    Renames IB's lower-case fields to the capitalized column names used across
    this project and sets a sorted ``Date`` index.
    """
    data = util.df(all_bars)
    data = data.rename(columns={
        "date": "Date",
        "open": "Open",
        "high": "High",
        "low":"Low",
        "close":"Close",
        "volume":"Volume",
        "avarage":"Avarage",
        "barCount":"BarCount"
    })
    #Make date index
    data['Date'] = pd.to_datetime(data['Date'])
    data.set_index('Date', inplace=True)
    data = data.sort_index()
    return data
