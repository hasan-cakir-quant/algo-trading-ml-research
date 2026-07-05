"""Feature engineering: resample intraday bars to a higher time frame and build
volume-profile / money-flow / volatility / return features plus lagged columns.

Typical pipeline:
    ``add_time_bucket`` -> ``pre_process`` (or ``pre_process_live``) -> ``lag_data``
"""

import pandas as pd
import numpy as np
import sys

from hcustom_indicator.fixed_range_volume_profile import FixedRangeVolumeProfile
from decimal import Decimal


# add bigger time frame to another column
def add_time_bucket(data,bigger_time_frame="Day",floor_unit="d"):
    """Add a column bucketing each row into a higher time frame (default daily).

    Args:
        data (pd.DataFrame): Intraday bars indexed by datetime.
        bigger_time_frame (str): Name of the bucket column to create.
        floor_unit (str): Pandas floor frequency (``'d'`` = day) for the bucket.
    """
    data[bigger_time_frame] = data.index.floor(floor_unit)
    return data


#custom aggregation, this function might be changed
def custom_poc_agg(x: pd.DataFrame) -> pd.Series:
    """Aggregate one time-frame bucket into a single feature row.

    Produces OHLC, summed volume/bar-count, VWAP, volume-profile POC/VAH/VAL,
    Chaikin Money Flow (CMF) and a volatility estimate for the bucket.
    """
    volume_profile_calculator = FixedRangeVolumeProfile(x, num_slices=40, value_area_percentage=0.7)
    volume_profiles, poc_price, value_area, value_area_high, value_area_low = volume_profile_calculator.calculate_volume_profile()
    # --- Chaikin Money Flow calculation ---
    high = x['High']
    low = x['Low']
    close = x['Close']
    volume = x['Volume']

    # Money Flow Multiplier
    mfm = (2 * close - high - low) / (high - low).replace(0, np.nan)  # avoid divide by zero

    # Money Flow Volume
    mfv = mfm * volume

    # Chaikin Money Flow over the aggregation window
    cmf = mfv.sum() / volume.sum() if volume.sum() != 0 else 0

    # --- Volatility (standard deviation of log returns) ---
    returns = np.log(close / close.shift(1)).dropna()
    volatility = returns.std() * np.sqrt(len(returns)) if len(returns) > 0 else 0

    return pd.Series({
        'Open': x['Open'].iloc[0],
        'High': x['High'].max(),
        'Low': x['Low'].min(),
        'Close': x['Close'].iloc[-1],
        'Volume': x['Volume'].sum(),
        'BarCount': x['BarCount'].sum(),
        'VWAP': (x['Close'] * x['Volume']).sum() / x['Volume'].sum(),
        'POC':poc_price,
        'VAH':value_area_high,
        'VAL':value_area_low,
        'CMF': cmf,
        'Volatility': volatility
    })



#Return Classifier
def classify_return(x,threshold=0.005):
    """Binary label: 1 if the return exceeds ``threshold``, else 0."""
    if x >threshold:
        return 1
    else:
        return 0

#Make bigger time frame index after aggregation
#Measure Return and T+1 Return
#Encode Return
def pre_process(data,bigger_time_frame="Day"):
    """Build the training feature set: aggregate, compute return + next-period
    return (``T+1``), and encode both as binary labels.

    Returns a higher-time-frame DataFrame indexed by date, NaNs dropped.
    """
    #Aggregate
    bigger_time_frame_data = (
        data
        .groupby(bigger_time_frame)
        .apply(custom_poc_agg, include_groups=False)
        .reset_index()
    )
    bigger_time_frame_data.rename(columns={bigger_time_frame: 'Date'}, inplace=True)
    bigger_time_frame_data['Date'] = pd.to_datetime(bigger_time_frame_data['Date'])
    bigger_time_frame_data.set_index('Date', inplace=True)

    #Return and T+1 Return
    bigger_time_frame_data['Return'] = bigger_time_frame_data['Close'].pct_change()
    bigger_time_frame_data['T+1 Return']=bigger_time_frame_data['Return'].shift(-1)

    #Encode Return
    bigger_time_frame_data['ReturnEncoded'] = bigger_time_frame_data['Return'].apply(classify_return)
    bigger_time_frame_data['T+1 ReturnEncoded']=bigger_time_frame_data['T+1 Return'].apply(classify_return)
    bigger_time_frame_data=bigger_time_frame_data.dropna()
    return pd.DataFrame(bigger_time_frame_data)

def pre_process_live(data,bigger_time_frame="Day"):
    """Live-scoring variant of :func:`pre_process`.

    Omits the forward-looking ``T+1`` columns (unknown in real time) so the most
    recent bar is retained for prediction.
    """
    #Aggregate
    bigger_time_frame_data = (
        data
        .groupby(bigger_time_frame)
        .apply(custom_poc_agg, include_groups=False)
        .reset_index()
    )
    bigger_time_frame_data.rename(columns={bigger_time_frame: 'Date'}, inplace=True)
    bigger_time_frame_data['Date'] = pd.to_datetime(bigger_time_frame_data['Date'])
    bigger_time_frame_data.set_index('Date', inplace=True)

    #Return
    bigger_time_frame_data['Return'] = bigger_time_frame_data['Close'].pct_change()

    #Encode Return
    bigger_time_frame_data['ReturnEncoded'] = bigger_time_frame_data['Return'].apply(classify_return)
    bigger_time_frame_data=bigger_time_frame_data.dropna()
    return pd.DataFrame(bigger_time_frame_data)


def lag_data(data,cols=['BarCount','Volume','POC'],lags=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]):
    """Append shifted (lagged) copies of ``cols`` so past values become features.

    Returns:
        tuple: ``(data_with_lags, lag_column_names)``. Rows with NaNs introduced
        by the shifts are dropped.
    """
    lags_col=[]
    for col in cols:
        for lag in lags:
            col_name=f'{col}_lag_{lag}'
            data[col_name] = data[col].shift(lag)
            lags_col.append(col_name)
    data=data.dropna()
    return data,lags_col
