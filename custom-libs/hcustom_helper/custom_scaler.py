"""A rolling, per-column scaler for time-series features.

Unlike scikit-learn scalers that use global statistics, ``CustomTimeSeriesScaler``
standardizes each column against a *rolling* window, which better reflects the
non-stationary nature of market data. Each column can be transformed differently
(log, rolling z-score, log + rolling z-score, or left untouched).
"""

import pandas as pd
import numpy as np

class CustomTimeSeriesScaler:
    """Apply per-column log / rolling z-score transforms driven by a config dict."""

    def __init__(self, window=20):
        """
        window: rolling window size for rolling standardization
        """
        self.window = window
        self.fitted = False

    def fit_transform(self, df, config):
        """
        df: pandas DataFrame containing your features
        config: dict specifying transformations, example:
            {
                'log': ['Volume','BarCount'],
                'zscore': ['CMF','POC'],
                'log_zscore': ['Volume','BarCount'],
                'none': ['POC_lag_1', 'CMF_lag_1']
            }
        Returns: transformed DataFrame
        """
        df = df.copy()

        for col in df.columns:
            # Determine transformation for this column
            if 'log_zscore' in config and col in config['log_zscore']:
                # Log-compress, then standardize against the rolling window.
                df[col+'_scaled'] = np.log1p(df[col])
                df[col+'_scaled'] = (df[col+'_scaled'] - df[col+'_scaled'].rolling(self.window).mean()) / df[col+'_scaled'].rolling(self.window).std()

            elif 'log' in config and col in config['log']:
                # Log compression only (useful for heavy-tailed volume-like data).
                df[col+'_scaled'] = np.log1p(df[col])

            elif 'zscore' in config and col in config['zscore']:
                # Rolling standardization (subtract rolling mean, divide rolling std).
                df[col+'_scaled'] = (df[col] - df[col].rolling(self.window).mean()) / df[col].rolling(self.window).std()

            elif 'none' in config and col in config['none']:
                # Explicitly requested passthrough.
                df[col+'_scaled'] = df[col]

            else:
                # If column not specified, leave as-is
                df[col+'_scaled'] = df[col]

        df.dropna(inplace=True)  # Remove NaNs from rolling calculations
        self.fitted = True
        # Return only the generated *_scaled columns.
        return df[[c for c in df.columns if c.endswith('_scaled')]]

    def transform_new(self, df, config):
        """Transform unseen data, recomputing rolling stats on that data.

        Requires :meth:`fit_transform` to have been called at least once.
        """
        if not self.fitted:
            raise Exception("Call fit_transform on training data first.")
        return self.fit_transform(df, config)  # recompute rolling stats on new data
