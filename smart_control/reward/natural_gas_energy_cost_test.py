"""Tests for natural_gas_energy_cost."""

from absl.testing import absltest
from absl.testing import parameterized
import pandas as pd

from smart_control.reward import natural_gas_energy_cost
from smart_control.utils import constants


class NaturalGasEnergyCostTest(parameterized.TestCase):

  def test_zero_energy_use(self):
    start_time = pd.Timestamp('2021-05-06 10:00:00+0')
    end_time = pd.Timestamp('2021-05-06 11:00:00+0')

    cost = natural_gas_energy_cost.NaturalGasEnergyCost()
    self.assertEqual(
        0.0,
        cost.cost(start_time=start_time, end_time=end_time, energy_rate=0.0),
    )
    self.assertEqual(
        0.0,
        cost.carbon(start_time=start_time, end_time=end_time, energy_rate=0.0),
    )

  @parameterized.parameters(
      [(1, 9.02), (3, 7.77), (6, 6.86), (9, 6.99), (12, 8.98)]
  )
  def test_energy_cost(self, month, expected_cost):
    # Source: https://www.traditionaloven.com/tutorials/energy/
    # convert-cubic-foot-natural-gas-to-kilo-watt-hr-kwh.html
    # 1000 cubic feet = 293.071 kWh = 293071 Wh
    energy_rate = 293071.0  # W
    # Choose one hour to make it convertible.
    dt = pd.Timedelta(1.0, unit='hour')
    start_time = pd.Timestamp(year=2020, month=month, day=5, hour=8)
    end_time = start_time + dt
    cost = natural_gas_energy_cost.NaturalGasEnergyCost()
    cost_estimate = cost.cost(start_time, end_time, energy_rate)
    self.assertAlmostEqual(expected_cost, cost_estimate, 2)

  def test_cost_across_year_boundary(self):
    cost = natural_gas_energy_cost.NaturalGasEnergyCost(
        gas_price_by_month=[8.0] + [4.0] * 11
    )
    # At 1000 cubic feet/hour, bill 15 minutes in December and 45 in January.
    energy_rate = constants.KWH_PER_KFT3_GAS * 1000.0
    start_time = pd.Timestamp('2023-12-31 23:45', tz='America/Los_Angeles')
    end_time = start_time + pd.Timedelta(hours=1)
    self.assertAlmostEqual(7.0, cost.cost(start_time, end_time, energy_rate))

  @parameterized.parameters(
      [
          ('2020-10-31 23:45', 'America/Havana'),  # Midnight repeats.
          ('2014-07-31 23:45', 'Africa/Cairo'),  # Midnight is skipped.
      ]
  )
  def test_cost_across_midnight_clock_change(self, start, timezone):
    start_time = pd.Timestamp(start, tz=timezone)
    end_time = start_time + pd.Timedelta(hours=1)
    prices = [4.0] * 12
    prices[end_time.month - 1] = 8.0
    cost = natural_gas_energy_cost.NaturalGasEnergyCost(
        gas_price_by_month=prices
    )
    energy_rate = constants.KWH_PER_KFT3_GAS * 1000.0
    # The first 15 minutes use the old rate regardless of the clock change.
    self.assertAlmostEqual(7.0, cost.cost(start_time, end_time, energy_rate))

  def test_cost_across_leap_month(self):
    cost = natural_gas_energy_cost.NaturalGasEnergyCost(
        gas_price_by_month=[1.0, 2.0, 3.0] + [4.0] * 9
    )
    energy_rate = constants.KWH_PER_KFT3_GAS * 1000.0
    start_time = pd.Timestamp('2024-01-31 23:00')
    end_time = pd.Timestamp('2024-03-01 01:00')
    self.assertAlmostEqual(
        1.0 + 29 * 24 * 2.0 + 3.0, cost.cost(start_time, end_time, energy_rate)
    )

  def test_carbon_emisison(self):
    # Source:
    # https://www.eia.gov/environment/emissions/co2_vol_mass.php
    # 1 million BTUs nat gas generate 53.1 kg C02.
    energy_rate = 1.0e6 * constants.JOULES_PER_BTU / 3600.0
    dt = pd.Timedelta(1.0, unit='hour')
    start_time = pd.Timestamp(year=2020, month=1, day=5, hour=8)
    end_time = start_time + dt

    cost = natural_gas_energy_cost.NaturalGasEnergyCost()
    carbon_estimate = cost.carbon(start_time, end_time, energy_rate)
    self.assertAlmostEqual(53.1, carbon_estimate, 1)

  def test_invalid_carbon_emission(self):
    dt = pd.Timedelta(1.0, unit='hour')
    start_time = pd.Timestamp(year=2020, month=1, day=5, hour=8)
    end_time = start_time + dt
    cost = natural_gas_energy_cost.NaturalGasEnergyCost()
    energy_rate = -1.0
    self.assertEqual(0.0, cost.carbon(start_time, end_time, energy_rate))

  def test_invalid_carbon_cost(self):
    dt = pd.Timedelta(1.0, unit='hour')
    start_time = pd.Timestamp(year=2020, month=1, day=5, hour=8)
    end_time = start_time + dt
    cost = natural_gas_energy_cost.NaturalGasEnergyCost()
    energy_rate = -1.0
    self.assertEqual(0.0, cost.cost(start_time, end_time, energy_rate))

  def test_invalid_gas_price_by_month_length(self):
    """ValueError if gas_price_by_month does not have exactly 12 values."""
    with self.assertRaisesRegex(
        ValueError, 'Gas price per month must have exactly 12 values'
    ):
      natural_gas_energy_cost.NaturalGasEnergyCost(
          gas_price_by_month=[1.0, 2.0, 3.0]  # Only 3 values instead of 12
      )


if __name__ == '__main__':
  absltest.main()
