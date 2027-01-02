"""Energy carbon and cost model for electricity."""

from typing import Iterator, Sequence

import gin
import numpy as np
import pandas as pd
import pint

from smart_control.models.base_energy_cost import BaseEnergyCost
from smart_control.utils import conversion_utils

UNIT = pint.UnitRegistry()
UNIT.define("cents_per_kWh = cents / kWh")
UNIT.define("usd_per_Ws = USD / W / s")
UNIT.define("kg_per_MWh = kg / MWh")
UNIT.define("Watt = J / s")

# Source:
# Google Carbon Free Reporting Dashboard
# US-SVL-BORD1212
# Units kg Carbon / MWh
CARBON_EMISSION_BY_HOUR = (
    88.19666493,
    87.79190866,
    87.87607686,
    87.83054163,
    88.00279618,
    88.19648183,
    89.70663283,
    93.97947901,
    98.85868291,
    100.7853521,
    101.3866866,
    101.7795612,
    102.5919168,
    103.4403736,
    104.1380294,
    104.7359292,
    102.0714466,
    97.04226176,
    93.57895651,
    92.46355045,
    91.72914657,
    90.69209747,
    89.76552213,
    88.99950995,
) * UNIT.kg_per_MWh

# Time-of use schedule source (PG&E) for commercial/industrial:
# https://www.pge.com/includes/docs/pdfs/mybusiness/energysavingsrebates/economicdevelopment/factsheet/ed-comind_e_rates_v4.pdf
# Actual values estimated from Joint Rate Comparisons PG&E - MCE,
# Large Commercial and Industrial
# https://www.pge.com/pge_global/common/pdfs/customer-service/other-services/alternative-energy-providers/community-choice-aggregation/mce_rateclasscomparison.pdf
# Units cents / kWh
WEEKDAY_PRICE_BY_HOUR = (
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    18.0,
    18.0,
    18.0,
    18.0,
    18.0,
    18.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
) * UNIT.cents_per_kWh
WEEKEND_PRICE_BY_HOUR = (
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
    16.0,
) * UNIT.cents_per_kWh


@gin.configurable()
class ElectricityEnergyCost(BaseEnergyCost):
  """Energy cost and carbon emission model for reward function."""

  def __init__(
      self,
      weekday_energy_prices: Sequence[float] = WEEKDAY_PRICE_BY_HOUR,
      weekend_energy_prices: Sequence[float] = WEEKEND_PRICE_BY_HOUR,
      carbon_emission_rates: Sequence[float] = CARBON_EMISSION_BY_HOUR,
  ):
    if len(weekday_energy_prices) != 24:
      raise ValueError("Energy cost rates must have 24 entries.")

    if len(weekend_energy_prices) != 24:
      raise ValueError("Energy cost rates must have 24 entries.")

    if len(carbon_emission_rates) != 24:
      raise ValueError("Carbon emission rates must have 24 entries.")

    # Convert the emission rates from kg / MWh to kg / Ws.
    self._carbon_emission_rates = (
        np.array(carbon_emission_rates) / 1.0e6 / 3600.0
    )

    # Convert the energy rates to USD / W / s
    self._weekday_energy_prices = (
        np.array(weekday_energy_prices)
        / 100.0
        / 1000.0
        / 3600.0
        * UNIT.usd_per_Ws
    )
    self._weekend_energy_prices = (
        np.array(weekend_energy_prices)
        / 100.0
        / 1000.0
        / 3600.0
        * UNIT.usd_per_Ws
    )

  @staticmethod
  def _hourly_intervals(
      start: pd.Timestamp, end: pd.Timestamp
  ) -> Iterator[tuple[pd.Timestamp, float]]:
    """Yield local tariff hours and elapsed seconds, including partial hours."""
    if end < start:
      raise ValueError("End time must not precede start time.")
    if start.tz is not None:
      end = end.tz_convert(start.tz)
    while start < end:
      # Add elapsed time so a repeated hour is counted twice at fall-back.
      boundary = start + pd.Timedelta(
          hours=1,
          minutes=-start.minute,
          seconds=-start.second,
          microseconds=-start.microsecond,
          nanoseconds=-start.nanosecond,
      )
      stop = min(boundary, end)
      if start.utcoffset() != stop.utcoffset():
        # Some clocks change within a tariff hour (e.g. at 02:45 in
        # Pacific/Chatham). Find the first instant with the new offset.
        low = start
        while (stop - low).value > 1:
          mid = low + pd.Timedelta((stop - low).value // 2, unit="ns")
          if mid.utcoffset() == start.utcoffset():
            low = mid
          else:
            stop = mid
      yield start, (stop - start).value / 1e9
      start = stop

  def cost(
      self, start_time: pd.Timestamp, end_time: pd.Timestamp, energy_rate: float
  ) -> float:
    """Returns the cost of energy from this time step.

    Args:
      start_time: start of window
      end_time: end of window
      energy_rate: power applies in W, if negative then energy is drawn away
        (i.e., cooling), positive energy_rate means heating.

    Returns:
      cost in USD for the energy consumed over the interval.
    """
    total = 0.0
    for hour, seconds in self._hourly_intervals(start_time, end_time):
      prices = (
          self._weekday_energy_prices
          if conversion_utils.is_work_day(hour)
          else self._weekend_energy_prices
      )
      total += prices[hour.hour].magnitude * seconds
    return total * np.abs(energy_rate)

  def carbon(
      self, start_time: pd.Timestamp, end_time: pd.Timestamp, energy_rate: float
  ) -> float:
    """Returns the carbon produced in this time step.

    Args:
      start_time: start of window
      end_time: end of window
      energy_rate: power applies in W, if negative then energy is drawn away
        (i.e., cooling), positive energy_rate means heating.

    Returns:
      carbon emitted [kg] for the energy consumed over the interval.
    """
    total = 0.0
    for hour, seconds in self._hourly_intervals(start_time, end_time):
      total += self._carbon_emission_rates[hour.hour] * seconds
    return total * np.abs(energy_rate)
