"""Read locally stored historical price data from CSV files."""

import pandas as pd


# To read historical price data from csv file
def read_file_data(file_path):
    """Load an OHLCV CSV into a chronologically sorted, date-indexed DataFrame.

    Args:
        file_path (str): Path to a CSV file that contains a ``Date`` column.

    Returns:
        pd.DataFrame: Data indexed by ``Date`` and sorted oldest-to-newest.
    """
    # Parse the Date column as datetimes and use it directly as the index.
    data = pd.read_csv(file_path, parse_dates=["Date"],index_col="Date");
    # Ensure ascending (oldest first) order so time-series operations are valid.
    data = data.sort_index(ascending=True)
    return data
