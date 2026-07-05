"""Fixed-Range Volume Profile.

Splits a price range into a fixed number of horizontal slices, sums the volume
traded in each, and derives:

* **POC** (Point of Control) -- the price slice with the most volume.
* **Value Area** -- the contiguous band around the POC that contains a target
  share (default 70%) of the total volume, exposed as VAH / VAL (high / low).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class FixedRangeVolumeProfile:
    """Compute a volume profile, POC and value area for a window of bars."""

    def __init__(self, data, num_slices, value_area_percentage=0.7):
        """
        Args:
            data (pd.DataFrame): Bars with ``Close``, ``High``, ``Low`` and ``Volume``.
            num_slices (int): Number of horizontal price slices to bucket volume into.
            value_area_percentage (float): Target share of total volume for the
                value area (0.7 = 70%).
        """
        self.data = data
        # Profile spans the min-to-max closing price over the window.
        self.price_range = (min(data['Close']), max(data['Close']))
        self.num_slices = num_slices
        self.value_area_percentage = value_area_percentage

    def calculate_volume_profile(self):
        """Return ``(volume_profiles, poc_price, value_area, vah, val)``.

        ``volume_profiles`` is the per-slice volume list; ``value_area`` is the
        ``(start_price, end_price)`` tuple bounding the value area.
        """
        start_price, end_price = self.price_range
        slice_increment = (end_price - start_price) / self.num_slices

        volume_profiles = []

        # Sum the volume whose close falls inside each price slice.
        for i in range(self.num_slices):
            slice_start = start_price + i * slice_increment
            slice_end = slice_start + slice_increment
            slice_data = self.data[(self.data['Close'] >= slice_start) & (self.data['Close'] <= slice_end)]
            volume_profile = slice_data['Volume'].sum()
            volume_profiles.append(volume_profile)

        # Determine POC
        max_volume_index = np.argmax(volume_profiles)
        poc_price = start_price + max_volume_index * slice_increment
        poc_volume = volume_profiles[max_volume_index]

        # Determine Value Area
        value_area_volume = poc_volume
        value_area_start = poc_price
        value_area_end = poc_price

        # Step 4 and 5
        # Expand symmetrically outward from the POC, accumulating volume until the
        # value-area target percentage of total volume is reached.
        for i in range(1, self.num_slices): # Check two rows above and below POC
            above_index = max_volume_index - i
            below_index = max_volume_index + i

            if above_index >= 0:
                value_area_volume += volume_profiles[above_index]
                value_area_start = start_price + above_index * slice_increment

            if below_index < len(volume_profiles):
                value_area_volume += volume_profiles[below_index]
                value_area_end = start_price + below_index * slice_increment

            # Step 8
            if value_area_volume >= sum(volume_profiles) * self.value_area_percentage:
                break

        # Determine VAH and VAL
        # Map the value-area price band back to actual traded highs/lows.
        value_area_data = self.data[(self.data['Close'] >= value_area_start) & (self.data['Close'] <= value_area_end)]
        value_area_high = value_area_data['High'].max()
        value_area_low = value_area_data['Low'].min()

        return volume_profiles, poc_price, (value_area_start, value_area_end), value_area_high, value_area_low

    def plot_volume_profiles(self):
        """Plot the volume profile as a bar chart with POC, Value Area, VAH, VAL."""
        volume_profiles, poc_price, value_area, value_area_high, value_area_low = self.calculate_volume_profile()

        start_price, end_price = self.price_range
        slice_increment = (end_price - start_price) / self.num_slices
        slice_starts = np.arange(start_price, end_price, slice_increment)

        plt.figure(figsize=(10, 6))
        plt.bar(slice_starts, volume_profiles, width=slice_increment, align='edge')

        # Plot POC
        plt.axvline(x=poc_price, color='red', linestyle='--', label='POC')

        # Plot Value Area
        value_area_start, value_area_end = value_area
        plt.axvspan(value_area_start, value_area_end, color='yellow', alpha=0.3, label='Value Area')

        # Plot VAH and VAL
        plt.axvline(x=value_area_high, color='green', linestyle='--', label='VAH')
        plt.axvline(x=value_area_low, color='blue', linestyle='--', label='VAL')

        plt.title("Volume Profiles with Overlapping Intervals")
        plt.xlabel("Price")
        plt.ylabel("Volume")
        plt.legend()
        plt.grid(True)
        plt.show()

    def create_volume_profile_dataframe(self):
        """Return the volume profile as a DataFrame of price-range / volume rows."""
        volume_profiles, _, _, _, _ = self.calculate_volume_profile()

        start_price, end_price = self.price_range
        slice_increment = (end_price - start_price) / self.num_slices

        slice_starts = np.arange(start_price, end_price, slice_increment)
        slice_ends = slice_starts + slice_increment

        df = pd.DataFrame({
            'Price Range': [f"{start}-{end}" for start, end in zip(slice_starts, slice_ends)],
            'Volume Profile': volume_profiles
        })

        return df
