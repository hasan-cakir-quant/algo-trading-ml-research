"""Swing pivot high / low detection.

A bar is a *pivot high* when its high is strictly greater than the highs of the
N bars on either side of it (and vice versa for a *pivot low*). Uses a sliding
window of size ``2 * N + 1`` so the pivot candidate always sits in the middle.
"""

from enum import Enum
from collections import deque

class PivotPointType(Enum):
    """Marker stored in the output ``Pivot Info`` column."""
    High = 1
    Low = -1
    None_ = 0

class PivotHighLow:
    """Detect swing pivot highs and lows across an OHLC DataFrame."""

    def __init__(self):
        pass

    def _find_next_high_pivot_point(self, window_highs, surrounding_bars_count_high):
        """Return the middle bar if it is the strict high of the window, else None."""
        middle_point_index = surrounding_bars_count_high
        middle_point = window_highs[middle_point_index]

        # Check if all surrounding bars have lower highs than the middle point high
        is_high = True
        for i in range(len(window_highs)):
            if i != middle_point_index and window_highs[i]['High'] >= middle_point['High']:
                is_high = False
                break

        if is_high:
            return middle_point
        else:
            return None

    def _find_next_low_pivot_point(self, window_lows, surrounding_bars_count_low):
        """Return the middle bar if it is the strict low of the window, else None."""
        middle_point_index = surrounding_bars_count_low
        middle_point = window_lows[middle_point_index]

        # Check if all surrounding bars have higher lows than the middle point low
        is_low = True
        for i in range(len(window_lows)):
            if i != middle_point_index and window_lows[i]['Low'] <= middle_point['Low']:
                is_low = False
                break

        if is_low:
            return middle_point
        else:
            return None

    def calculate_pivot_points(self, df, surrounding_bars_count_high=10, surrounding_bars_count_low=10):
        """Tag each row of ``df`` with a ``Pivot Info`` value (High / Low / None).

        Args:
            df (pd.DataFrame): OHLC data; must have ``High`` and ``Low`` columns.
            surrounding_bars_count_high (int): Bars required on each side of a high.
            surrounding_bars_count_low (int): Bars required on each side of a low.

        Returns:
            pd.DataFrame: The same frame with an added ``Pivot Info`` column.
        """
        # Rolling windows sized so the candidate bar sits at the center.
        window_highs = deque(maxlen=surrounding_bars_count_high*2+1)
        window_lows = deque(maxlen=surrounding_bars_count_low*2+1)

        # Initialize flags to keep track of whether a high or low pivot point has been detected
        high_detected = False
        low_detected = False
        df['Pivot Info'] = PivotPointType.None_.value

        for idx, row in df.iterrows():
            window_highs.append(row)
            window_lows.append(row)

            high_point = None
            low_point = None

            # Only evaluate once the window is full (candidate is centered).
            if len(window_highs) == window_highs.maxlen:
                high_point = self._find_next_high_pivot_point(window_highs, surrounding_bars_count_high)

            if len(window_lows) == window_lows.maxlen:
                low_point = self._find_next_low_pivot_point(window_lows, surrounding_bars_count_low)

            # Check if a new high pivot point has been detected
            if high_point is not None:
                df.loc[df.index == high_point.name, 'Pivot Info'] = PivotPointType.High.value
                high_detected = True
                low_detected = False

            # Check if a new low pivot point has been detected
            elif low_point is not None:
                df.loc[df.index == low_point.name, 'Pivot Info'] = PivotPointType.Low.value
                high_detected = False
                low_detected = True

        return df
