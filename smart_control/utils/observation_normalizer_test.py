"""Tests for observation_normalizer."""

from absl.testing import absltest

from smart_control.proto import smart_control_building_pb2
from smart_control.proto import smart_control_normalization_pb2
from smart_control.utils import observation_normalizer

_DEVICES = ['a', 'a', 'b', 'b', 'c', 'c']
_MEASUREMENTS = [
    'zone_air_temperature',
    'damper_percentage',
    'supply_air_flowrate',
    'supply_water_setpoint',
    'heating_percentage',
    'discharge_air_flowrate',
]
_NATIVE_VALUES = [294.0, 0.6, 0.25, 310.0, 60.0, -0.5]
_NORMALIZED_VALUES = [-0.32, 0.20000005, -0.125, 0.0, 0.0, -0.5]


class ObservationNormalizerTest(absltest.TestCase):

  def test_preserves_noncontinuous_and_absent_values(self):
    response = smart_control_building_pb2.ObservationResponse()
    for fields in (
        {'integer_value': 7},
        {'binary_value': False},
        {'categorical_value': 'cooling'},
        {'string_value': 'standby'},
        {},
    ):
      response.single_observation_responses.add(**fields)
    normalizer = observation_normalizer.StandardScoreObservationNormalizer(
        self._get_normalization_constants()
    )
    for transform in (normalizer.normalize, normalizer.denormalize):
      self.assertEqual(transform(response), response)

  def test_denormalize(self):
    normalized_response = self._get_test_observation_response(
        _DEVICES, _MEASUREMENTS, _NORMALIZED_VALUES
    )
    expected_native_response = self._get_test_observation_response(
        _DEVICES, _MEASUREMENTS, _NATIVE_VALUES
    )
    normalization_constants = self._get_normalization_constants()
    normalizer = observation_normalizer.StandardScoreObservationNormalizer(
        normalization_constants
    )
    native_response = normalizer.denormalize(normalized_response)

    self.assertEqual(expected_native_response, native_response)

  def test_normalize(self):

    expected_normalized_response = self._get_test_observation_response(
        _DEVICES, _MEASUREMENTS, _NORMALIZED_VALUES
    )
    normalization_constants = self._get_normalization_constants()
    native_response = self._get_test_observation_response(
        _DEVICES, _MEASUREMENTS, _NATIVE_VALUES
    )
    normalizer = observation_normalizer.StandardScoreObservationNormalizer(
        normalization_constants
    )
    normalized_response = normalizer.normalize(native_response)

    self.assertEqual(expected_normalized_response, normalized_response)

  def _get_test_observation_response(self, devices, measurements, values):
    assert len(devices) == len(measurements) == len(values)
    observation_request = smart_control_building_pb2.ObservationRequest()
    single_observation_responses = []
    for device, measurement, value in zip(devices, measurements, values):
      single_observation_request = (
          smart_control_building_pb2.SingleObservationRequest(
              device_id=device, measurement_name=measurement
          )
      )
      observation_request.single_observation_requests.append(
          single_observation_request
      )
      single_observation_responses.append(
          smart_control_building_pb2.SingleObservationResponse(
              single_observation_request=single_observation_request,
              continuous_value=value,
          )
      )
    response = smart_control_building_pb2.ObservationResponse(
        single_observation_responses=single_observation_responses,
        request=observation_request,
    )
    return response

  def _get_normalization_constants(self):
    return {
        'zone_air_temperature': (
            smart_control_normalization_pb2.ContinuousVariableInfo(
                id='temperature', sample_mean=310.0, sample_variance=50 * 50
            )
        ),
        'supply_water_setpoint': (
            smart_control_normalization_pb2.ContinuousVariableInfo(
                id='supply_water_setpoint',
                sample_mean=310.0,
                sample_variance=50 * 50,
            )
        ),
        'discharge_air_flowrate': (
            smart_control_normalization_pb2.ContinuousVariableInfo(
                id='discharge_air_flowrate',
                sample_mean=0.5,
                sample_variance=4.0,
            )
        ),
        'supply_air_flowrate': (
            smart_control_normalization_pb2.ContinuousVariableInfo(
                id='discharge_air_flowrate',
                sample_mean=0.5,
                sample_variance=4.0,
            )
        ),
        'differential_pressure': (
            smart_control_normalization_pb2.ContinuousVariableInfo(
                id='differential_pressure',
                sample_mean=20000.0,
                sample_variance=100000.0,
            )
        ),
        'damper_percentage': (
            smart_control_normalization_pb2.ContinuousVariableInfo(
                id='damper_percentage', sample_mean=0.5, sample_variance=0.25
            )
        ),
        'heating_percentage': (
            smart_control_normalization_pb2.ContinuousVariableInfo(
                id='heating_percentage', sample_mean=60.0, sample_variance=0.0
            )
        ),
        'request_count': smart_control_normalization_pb2.ContinuousVariableInfo(
            id='request_count', sample_mean=9, sample_variance=25.0
        ),
    }


if __name__ == '__main__':
  absltest.main()
