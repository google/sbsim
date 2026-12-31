"""Tests for energy_utils."""

from absl.testing import absltest
from absl.testing import parameterized

from smart_control.utils import energy_utils


class EnergyUtilsTest(parameterized.TestCase):

  def test_get_water_vapor_partial_pressure(self):
    temps = [t + 273.0 for t in [-40, -35, 0, 5, 10, 15, 20, 30, 40, 50, 60]]
    pressures = energy_utils.get_water_vapor_partial_pressure(temps)
    expected_pressures = [
        1.28500e-01,
        2.54350e-01,
        6.11150e00,
        9.19525e00,
        1.22790e01,
        1.78320e01,
        2.33850e01,
        4.24520e01,
        7.38130e01,
        1.23448e02,
        1.99330e02,
    ]

    for i in range(len(expected_pressures)):
      self.assertAlmostEqual(expected_pressures[i], pressures[i], 5)

  def test_get_humidity_ratio(self):
    expected = 0.00868
    actual = energy_utils.get_humidity_ratio([293], [0.6], [1.02])
    self.assertAlmostEqual(expected, actual[0], 4)

  def test_get_humidity_ratio_mismatched_lengths(self):
    """ValueError when input arrays have different lengths."""
    with self.assertRaisesRegex(
        ValueError, 'Input arrays must have equal length'
    ):
      energy_utils.get_humidity_ratio(
          temps=[293, 300],  # 2 elements
          relative_humidities=[0.6],  # 1 element
          pressures=[1.02],  # 1 element
      )

  @parameterized.parameters(1.5, 0.0, -0.1)
  def test_get_humidity_ratio_invalid_relative_humidity(self, invalid_rh):
    """ValueError when relative_humidity is outside (0, 1]."""
    with self.assertRaisesRegex(
        ValueError, r'Relative humidities must be in the range \(0, 1\]'
    ):
      energy_utils.get_humidity_ratio(
          temps=[293], relative_humidities=[invalid_rh], pressures=[1.02]
      )

  @parameterized.parameters(-1.0, 0.0)
  def test_get_humidity_ratio_invalid_pressure(self, invalid_pressure):
    """ValueError when pressure <= 0."""
    with self.assertRaisesRegex(
        ValueError, r'Pressures must be greater than 0'
    ):
      energy_utils.get_humidity_ratio(
          temps=[293], relative_humidities=[0.6], pressures=[invalid_pressure]
      )

  def test_get_air_conditioning_energy_rate(self):
    power = energy_utils.get_air_conditioning_energy_rate(
        air_flow_rates=[0.170],
        outside_temps=[288],
        outside_relative_humidities=[0.75],
        supply_temps=[393],
        ambient_pressures=[1.025],
    )
    self.assertAlmostEqual(18230.6705, power[0], 4)

  def test_get_air_conditioning_energy_rate_mismatched_lengths(self):
    """ValueError when input vectors have different lengths."""
    with self.assertRaisesRegex(
        ValueError, 'All input vectors must be of the same length'
    ):
      energy_utils.get_air_conditioning_energy_rate(
          air_flow_rates=[0.170, 0.180],  # 2 elements
          outside_temps=[288],  # 1 element
          outside_relative_humidities=[0.75],
          supply_temps=[393],
          ambient_pressures=[1.025],
      )

  @parameterized.named_parameters(
      ('brake_hp', None, 8.0, 100.0, 0.8, 0.85, 3, 17.904),
      ('design_hp', 10.0, None, None, None, None, 1, 6.3410),
      ('design_hp_motor_factor', 10.0, None, None, None, 0.6, 1, 4.4760),
  )
  def test_get_fan_power_valid(
      self,
      design_hp,
      brake_hp,
      fan_speed_percentage,
      supply_static_pressure,
      motor_factor,
      num_fans,
      expected,
  ):
    power = energy_utils.get_fan_power(
        design_hp=design_hp,
        brake_hp=brake_hp,
        fan_speed_percentage=fan_speed_percentage,
        supply_static_pressure=supply_static_pressure,
        motor_factor=motor_factor,
        num_fans=num_fans,
    )
    self.assertAlmostEqual(expected, power, places=2)

  def test_get_fan_power_invalid(self):
    with self.assertRaises(ValueError):
      _ = energy_utils.get_fan_power(
          fan_speed_percentage=20,
          supply_static_pressure=0.9,
          motor_factor=0.85,
          num_fans=3,
      )

  def test_get_air_volumetric_flowrate(self):
    flowrate = energy_utils.get_air_volumetric_flowrate(
        average_fan_speed_percentage=80.0, design_cfm=250.0
    )
    self.assertAlmostEqual(200.0, flowrate, places=4)

  @parameterized.named_parameters(
      ('fully_defined', 82.0, 68.0, 150.0, 80.0, 14.0, 2.0, 0.18514),
      ('no_air_flow', 82.0, 68.0, 0.0, 80.0, 9.0, 2.0, 0.0),
      ('no_fan_percentage', 82.0, 68.0, 150.0, 1.0, 12.0, 2.0, 0.0),
  )
  def test_get_compressor_power_thermal(
      self,
      mixed_air_temp,
      supply_air_temp,
      volumetric_flow_rate,
      fan_speed_percentage,
      eer,
      fan_heat_temp,
      expected,
  ):
    power = energy_utils.get_compressor_power_thermal(
        mixed_air_temp=mixed_air_temp,
        supply_air_temp=supply_air_temp,
        volumetric_flow_rate=volumetric_flow_rate,
        fan_speed_percentage=fan_speed_percentage,
        fan_heat_temp=fan_heat_temp,
        eer=eer,
    )
    self.assertAlmostEqual(expected, power, places=5)

  @parameterized.named_parameters(
      ('cooling_percentage', 12.0, 80.0, None, None, 13.0, 8.86153),
      ('stages', 12.0, None, 8, 10, 13.0, 8.86153),
      ('no_eer', 12.0, None, 8, 10, None, 9.600),
  )
  def test_get_compressor_power_utilization_valid(
      self,
      design_capacity,
      cooling_percentage,
      count_stages_on,
      total_stages,
      eer,
      expected,
  ):
    power = energy_utils.get_compressor_power_utilization(
        design_capacity=design_capacity,
        cooling_percentage=cooling_percentage,
        count_stages_on=count_stages_on,
        total_stages=total_stages,
        eer=eer,
    )
    self.assertAlmostEqual(expected, power, places=4)

  @parameterized.named_parameters(
      ('no_cooling_percentage', None, None, None),
      ('neg_cooling_percentage', -5.0, None, None),
      ('neg_stages', None, -8, 10),
      ('bigger_stages', None, 12, 10),
      ('zero_stages', None, 0, 0),
  )
  def test_get_compressor_power_utilization_invalid(
      self, cooling_percentage, count_stages_on, total_stages
  ):
    with self.assertRaises(ValueError):
      _ = energy_utils.get_compressor_power_utilization(
          design_capacity=12.0,
          cooling_percentage=cooling_percentage,
          count_stages_on=count_stages_on,
          total_stages=total_stages,
      )

  @parameterized.named_parameters(
      ('brake_horse_power', 0.8, 95.0, 6.0, None, 0.85, 3, 9.44953271),
      ('design_horse_power', 0.8, 95.0, None, 10.0, 0.85, 3, 13.386838),
  )
  def test_get_water_pump_power_valid(
      self,
      pump_duty_cycle,
      pump_speed_percantage,
      brake_horse_power,
      design_horse_power,
      motor_factor,
      num_pumps,
      expected,
  ):
    p1 = energy_utils.get_water_pump_power(
        pump_duty_cycle=pump_duty_cycle,
        pump_speed_percentage=pump_speed_percantage,
        brake_horse_power=brake_horse_power,
        design_motor_horse_power=design_horse_power,
        motor_factor=motor_factor,
        num_pumps=num_pumps,
    )
    self.assertAlmostEqual(expected, p1, places=4)

  @parameterized.parameters((None,), (5.0,))
  def test_zero_brake_power_overrides_design(self, design_hp):
    self.assertEqual(
        energy_utils.get_water_pump_power(
            pump_duty_cycle=1.0,
            brake_horse_power=0.0,
            design_motor_horse_power=design_hp,
        ),
        0.0,
    )

  def test_get_water_pump_power_invalid(self):
    with self.assertRaises(ValueError):
      _ = energy_utils.get_water_pump_power(
          pump_duty_cycle=0.8,
          pump_speed_percentage=95.0,
          motor_factor=0.6,
          num_pumps=3,
      )

  @parameterized.named_parameters(
      ('two_pumps', 3.0, 75.0, 2, 4.5), ('one_pump', 8.0, 30.0, 1, 2.4)
  )
  def test_get_water_volumetric_flow_rate(
      self, design_flow_rate, pump_speed_percentage, num_pumps_on, expected
  ):
    v_dot = energy_utils.get_water_volumetric_flow_rate(
        design_flow_rate=design_flow_rate,
        pump_speed_percentage=pump_speed_percentage,
        num_pumps_on=num_pumps_on,
    )
    self.assertAlmostEqual(expected, v_dot, places=4)

  def test_get_water_heating_energy_rate_negative(self):
    power = energy_utils.get_water_heating_energy_rate(
        volumetric_flow_rate=8.0,
        supply_water_temperature=99.0,
        return_water_temperature=100.0,
    )
    self.assertAlmostEqual(0.0, power, places=4)

  def test_get_water_heating_energy_rate(self):
    power = energy_utils.get_water_heating_energy_rate(
        volumetric_flow_rate=8.0,
        supply_water_temperature=131,
        return_water_temperature=100.0,
    )
    self.assertAlmostEqual(124000.0, power, places=4)

  def test_get_water_heating_energy_rate_primary(self):
    power = energy_utils.get_water_heating_energy_rate_primary(
        design_boiler_flow_rate=6.0,
        boiler_outlet_temperature=123.0,
        return_water_temperature=98.0,
        num_active_boilers=2,
    )
    self.assertAlmostEqual(150000.0, power, places=4)

  def test_get_water_heating_energy_rate_primary_secondary_valid(self):
    power = energy_utils.get_water_heating_energy_rate_primary_secondary(
        design_primary_boiler_flow_rate=8.0,
        design_secondary_boiler_flow_rate=10.0,
        boiler_outlet_temperature=131.0,
        return_water_temperature=90.0,
        num_active_boilers=2,
        num_active_secondary_pumps=2,
        avg_secondary_pump_speed_percentage=35,
    )
    self.assertAlmostEqual(143500.0, power, places=4)

  @parameterized.named_parameters(
      ('invalid_primary', -8.0, 10.0), ('invalid_secondary', 8.0, -10.0)
  )
  def test_get_water_heating_energy_rate_primary_secondary_invalid(
      self, design_primary_flow_rate, design_secondary_flow_rate
  ):
    with self.assertRaises(ValueError):
      _ = energy_utils.get_water_heating_energy_rate_primary_secondary(
          design_primary_boiler_flow_rate=design_primary_flow_rate,
          design_secondary_boiler_flow_rate=design_secondary_flow_rate,
          boiler_outlet_temperature=131.0,
          return_water_temperature=90.0,
          num_active_boilers=2,
          num_active_secondary_pumps=2,
          avg_secondary_pump_speed_percentage=35,
      )


if __name__ == '__main__':
  absltest.main()
