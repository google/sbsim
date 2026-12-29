"""Tensorflow-enabled Finite Difference calculator.

Iterative methods that loop through each control volume sequentially
are very slow with geometries that have many control volumes (CV). The
TFSimulator, instead, processes the finite differences as a set of
tensor operations.
"""

import enum
import functools
from typing import Mapping, Optional, Sequence

from absl import logging
import gin
import numpy as np
import pandas as pd
import tensorflow as tf

from smart_control.simulator import building as building_py
from smart_control.simulator import hvac_floorplan_based as hvac_py
from smart_control.simulator import simulator_flexible_floor_plan as simulator
from smart_control.simulator import weather_controller as weather_controller_py

# List of neighbors for a specific CV.
NeighborCoordinates = Sequence[simulator.CVCoordinates]
# Neighbors, indexable by a specific i,j coord.
Neighbors = Sequence[Sequence[NeighborCoordinates]]


# All CVs must be interior, exterior, or boundary positions.
class CVPositionType(enum.Enum):
  INTERIOR = 1
  EXTERIOR = 2
  BOUNDARY = 3


# All Boundary CVs must be either edge (three non-exterior neighbors), or
# corner (two non-exterior neighbors).
class CVBoundaryType(enum.Enum):
  EDGE = 1
  CORNER = 2


# All edge CVs must be top, bottom, left or right edges.
class CVEdgeOrientationType(enum.Enum):
  """Classifies edge CVs by orientation."""

  TOP = (1, 0.5, 1.0)
  BOTTOM = (2, 0.5, 1.0)
  LEFT = (3, 1.0, 0.5)
  RIGHT = (4, 1.0, 0.5)

  def __init__(
      self,
      value: int,
      vertical_scale_factor: float,
      horizontal_scale_factor: float,
  ):
    self._value_ = value
    self.vertical_scale_factor = vertical_scale_factor
    self.horizontal_scale_factor = horizontal_scale_factor


# All corner CVs must be top left, bottom right, bottom left, or top right.
class CVCornerOrientationType(enum.Enum):
  TOP_LEFT = (1, 0.5)
  BOTTOM_LEFT = (2, 0.5)
  BOTTOM_RIGHT = (3, 0.5)
  TOP_RIGHT = (4, 0.5)

  def __init__(self, value: int, scale_factor: float):
    self._value_ = value
    self.scale_factor = scale_factor


class CVType:
  """Classifies a CV based on its neighborhood and orientation.

  A CV can be interior with four neighbors, exterior with zero or one
  neighbor, or boundary with two or three neighbors. A boundary CV
  can be an edge with three neighbors, or a corner with two neighbors.

  Using a regular class instead of a data class to ensure consistent
  assignment of CV proprties.
  """

  def __init__(
      self,
      position: CVPositionType,
      boundary: Optional[CVBoundaryType] = None,
      edge: Optional[CVEdgeOrientationType] = None,
      corner: Optional[CVCornerOrientationType] = None,
  ):
    self.position = position
    self.boundary = boundary
    self.edge = edge
    self.corner = corner

    if self.position in [CVPositionType.EXTERIOR, CVPositionType.INTERIOR]:
      if (
          self.boundary is not None
          or self.edge is not None
          or self.corner is not None
      ):
        raise ValueError(
            'Cannot assign boundary properties to a non-boundary CV.'
        )
    elif self.position == CVPositionType.BOUNDARY:
      if self.edge is None and self.corner is None:
        raise ValueError('Boundary CVs must have edge or corner properties')

      if self.edge is not None and self.corner is not None:
        raise ValueError('Boundary CVs cannot be edge AND corner.')

      if self.boundary == CVBoundaryType.EDGE and self.edge is None:
        raise ValueError('Edge CVs must be assigned an edge orientation.')

      if self.boundary == CVBoundaryType.CORNER and self.corner is None:
        raise ValueError('Corner CVs must be assigned a corner orientation.')

  def __eq__(self, other) -> bool:

    if isinstance(other, CVType):
      return (
          self.position == other.position
          and self.boundary == other.boundary
          and self.edge == other.edge
          and self.corner == other.corner
      )
    return False

  @property
  def horizontal_scale_factor(self) -> float:
    """Returns the horizontal scale factor for this CV."""
    if self.position != CVPositionType.BOUNDARY:
      return 1.0
    match self.boundary:
      case CVBoundaryType.CORNER:
        if self.corner is None:
          raise ValueError('Corner CVs must be assigned a corner orientation.')
        return self.corner.scale_factor
      case CVBoundaryType.EDGE:
        if self.edge is None:
          raise ValueError('Edge CVs must be assigned an edge orientation.')
        return self.edge.horizontal_scale_factor
    raise ValueError('horizontal_scale_factor is not defined for this CV type.')

  @property
  def vertical_scale_factor(self) -> float:
    """Returns the vertical scale factor for this CV."""
    if self.position != CVPositionType.BOUNDARY:
      return 1.0
    match self.boundary:
      case CVBoundaryType.CORNER:
        if self.corner is None:
          raise ValueError('Corner CVs must be assigned a corner orientation.')
        return self.corner.scale_factor
      case CVBoundaryType.EDGE:
        if self.edge is None:
          raise ValueError('Edge CVs must be assigned an edge orientation.')
        return self.edge.vertical_scale_factor
    raise ValueError('vertical_scale_factor is not defined for this CV type.')


BoundaryCVMapping = Mapping[simulator.CVCoordinates, CVType]


def classify_cv(
    coords: simulator.CVCoordinates, neighbors: Neighbors
) -> CVType:
  """Classifies a CV based on its neighborhood.

  0-1 neighbors: EXTERIOR
  2 neighbors: CORNER
  3 neighbors: EDGE
  4 neighbors: INTERIOR

  Args:
    coords: i, j coords of the CV
    neighbors:  a lookup table of all the neighbors.

  Returns:
    a string that represents the CV
  """

  def _cv_type_corner_factory(
      corner: CVCornerOrientationType,
  ) -> CVType:

    return CVType(
        position=CVPositionType.BOUNDARY,
        boundary=CVBoundaryType.CORNER,
        corner=corner,
    )

  def _cv_corner_type(cv_neighbors: Sequence[tuple[int, int]]) -> CVType:
    if set([(i + 1, j), (i, j + 1)]) == set(cv_neighbors):
      return _cv_type_corner_factory(corner=CVCornerOrientationType.TOP_LEFT)
    if set([(i - 1, j), (i, j + 1)]) == set(cv_neighbors):
      return _cv_type_corner_factory(corner=CVCornerOrientationType.BOTTOM_LEFT)
    if set([(i + 1, j), (i, j - 1)]) == set(cv_neighbors):
      return _cv_type_corner_factory(corner=CVCornerOrientationType.TOP_RIGHT)
    if set([(i - 1, j), (i, j - 1)]) == set(cv_neighbors):
      return _cv_type_corner_factory(
          corner=CVCornerOrientationType.BOTTOM_RIGHT
      )
    raise ValueError(
        f"Wasn't able to determine which corner the CV {(i, j)} is."
    )

  def _cv_type_edge_factory(
      edge: CVEdgeOrientationType,
  ) -> CVType:

    return CVType(
        position=CVPositionType.BOUNDARY,
        boundary=CVBoundaryType.EDGE,
        edge=edge,
    )

  def _cv_edge_type(cv_neighbors: Sequence[tuple[int, int]]) -> CVType:
    edge = functools.partial(_cv_type_edge_factory)
    if set([(i, j + 1), (i, j - 1), (i + 1, j)]) == set(cv_neighbors):
      return edge(CVEdgeOrientationType.TOP)
    if set([(i, j - 1), (i, j + 1), (i - 1, j)]) == set(cv_neighbors):
      return edge(CVEdgeOrientationType.BOTTOM)
    if set([(i - 1, j), (i, j + 1), (i + 1, j)]) == set(cv_neighbors):
      return edge(CVEdgeOrientationType.LEFT)
    if set([(i - 1, j), (i, j - 1), (i + 1, j)]) == set(cv_neighbors):
      return edge(CVEdgeOrientationType.RIGHT)
    raise ValueError(f"Wasn't able to determine which edge the CV {(i, j)} is.")

  i, j = coords

  cv_neighbors = neighbors[i][j]
  match len(cv_neighbors):
    case 0:
      return CVType(position=CVPositionType.EXTERIOR)
    case 1:
      return CVType(position=CVPositionType.EXTERIOR)
    case 2:
      return _cv_corner_type(cv_neighbors)
    case 3:
      return _cv_edge_type(cv_neighbors)
    case 4:
      return CVType(position=CVPositionType.INTERIOR)
    case _:
      raise ValueError(
          f"Wasn't able to determine which CV type the CV {(i, j)} is."
      )


def get_cv_mapping(
    neighbors: Neighbors,
    position_criterion: CVPositionType = CVPositionType.BOUNDARY,
) -> BoundaryCVMapping:
  """Gets a map of all the non-interior cv_types."""

  boundary_cv_mapping = {}
  ni = len(neighbors)
  nj = len(neighbors[0])
  for i in range(ni):
    for j in range(nj):
      cv_type = classify_cv((i, j), neighbors)
      if cv_type.position == position_criterion:
        boundary_cv_mapping[(i, j)] = cv_type

  return boundary_cv_mapping


def get_cv_dimension_tensors(
    control_volume_cm: float,
    boundary_cv_mapping: BoundaryCVMapping,
    shape: tuple[int, int],
) -> tuple[tf.Tensor, tf.Tensor]:
  """Returns horizontal and vertical CV dimension tensors.

  Boundary control volumes have varying heights and widths, since they share
  a part with the outside. For example, edge boundary CVs have one side
  that is half width, depending on orientation, and corner CVs have both edges
  half width.

  Args:
    control_volume_cm: centimeters width of each interior control volume.
    boundary_cv_mapping: dict of all boundary elements.
    shape: shape of the target matrix.

  Returns:
    horizontal (u), vertical (v) dimension tensors.
  """

  def _compute_cv_dimension(cv_type: CVType) -> tuple[float, float]:
    """Sets the horizontal and vertical CV dimension for one CV."""

    return (
        control_volume_cm * cv_type.horizontal_scale_factor,
        control_volume_cm * cv_type.vertical_scale_factor,
    )

  horizontal_cv_dimension = np.full(shape, control_volume_cm, dtype=np.float32)
  vertical_cv_dimension = np.full(shape, control_volume_cm, dtype=np.float32)

  for (i, j), cv_type in boundary_cv_mapping.items():

    cv_horizontal_cv_dimension, cv_vertical_cv_dimension = (
        _compute_cv_dimension(cv_type)
    )
    vertical_cv_dimension[i][j] = cv_vertical_cv_dimension
    horizontal_cv_dimension[i][j] = cv_horizontal_cv_dimension

  t_horizontal_cv_dimension = tf.convert_to_tensor(
      horizontal_cv_dimension, dtype=tf.float32
  )
  t_vertical_cv_dimension = tf.convert_to_tensor(
      vertical_cv_dimension, dtype=tf.float32
  )
  return t_horizontal_cv_dimension, t_vertical_cv_dimension


def get_oriented_convection_coefficient_tensors(
    convection_coefficient_air: float,
    shape: tuple[int, int],
    boundary_cv_mapping: BoundaryCVMapping,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
  """Returns oriented convection coefficient tensors.

  Forced convection (wind) is the primary means of exchanging heat
  across the boundary CVs.

  To accommodate tensor operations, we have to create edge-oriented tensors
  for convection.

  Args:
    convection_coefficient_air: Outside air convection coefficient.
    shape: Tensor shape - should be identical to the other tensors, i.e., temp
    boundary_cv_mapping: dict of boundary CVs.

  Returns:
    tensors for convection coeffs: left, right, top, bottom, all of shape
  """

  def _set_edge_convection_coefficient(cv_type: CVType) -> None:
    """Sets the convection coefficient for one CV."""
    match cv_type.edge:
      case CVEdgeOrientationType.TOP:
        h_top_edge[i][j] = convection_coefficient_air
      case CVEdgeOrientationType.LEFT:
        h_left_edge[i][j] = convection_coefficient_air
      case CVEdgeOrientationType.RIGHT:
        h_right_edge[i][j] = convection_coefficient_air
      case CVEdgeOrientationType.BOTTOM:
        h_bottom_edge[i][j] = convection_coefficient_air

  def _set_corner_convection_coefficient(cv_type: CVType) -> None:
    match cv_type.corner:
      case CVCornerOrientationType.TOP_LEFT:
        h_top_edge[i][j] = convection_coefficient_air
        h_left_edge[i][j] = convection_coefficient_air
      case CVCornerOrientationType.TOP_RIGHT:
        h_top_edge[i][j] = convection_coefficient_air
        h_right_edge[i][j] = convection_coefficient_air
      case CVCornerOrientationType.BOTTOM_LEFT:
        h_bottom_edge[i][j] = convection_coefficient_air
        h_left_edge[i][j] = convection_coefficient_air
      case CVCornerOrientationType.BOTTOM_RIGHT:
        h_bottom_edge[i][j] = convection_coefficient_air
        h_right_edge[i][j] = convection_coefficient_air

  h_left_edge = np.full(shape, 0, dtype=np.float32)
  h_right_edge = np.full(shape, 0, dtype=np.float32)
  h_top_edge = np.full(shape, 0, dtype=np.float32)
  h_bottom_edge = np.full(shape, 0, dtype=np.float32)

  for (i, j), cv_type in boundary_cv_mapping.items():
    if cv_type.position == CVPositionType.BOUNDARY:
      if cv_type.boundary == CVBoundaryType.EDGE:
        _set_edge_convection_coefficient(cv_type)

      if cv_type.boundary == CVBoundaryType.CORNER:
        _set_corner_convection_coefficient(cv_type)

  t_h_left_edge = tf.convert_to_tensor(h_left_edge, dtype=tf.float32)
  t_h_right_edge = tf.convert_to_tensor(h_right_edge, dtype=tf.float32)
  t_h_top_edge = tf.convert_to_tensor(h_top_edge, dtype=tf.float32)
  t_h_bottom_edge = tf.convert_to_tensor(h_bottom_edge, dtype=tf.float32)
  return t_h_left_edge, t_h_right_edge, t_h_top_edge, t_h_bottom_edge


def get_oriented_conductivity_tensors(
    conductivity: np.ndarray,
    boundary_cv_mapping: BoundaryCVMapping,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
  """Returns oriented conductivity tensors.

  Conduction is a function of two adjacent CVs. On boundary CVs, there will be
  no conduction transfer, k = 0. On internal CVs there will be heat transfer,
  k > 0.

  The conductivity is split by sides of the CV, top, bottom, left and right.

  Args:
    conductivity: conductivity of the CV itself.
    boundary_cv_mapping: mapping that contains the coordinates of boundary CVs

  Returns:
    tensors for left, right, top, bottom conductivities.
  """

  k_left_edge = conductivity.copy()
  k_right_edge = conductivity.copy()
  k_top_edge = conductivity.copy()
  k_bottom_edge = conductivity.copy()

  for (i, j), cv_type in boundary_cv_mapping.items():
    if cv_type.position == CVPositionType.BOUNDARY:
      if cv_type.boundary == CVBoundaryType.EDGE:
        if cv_type.edge == CVEdgeOrientationType.TOP:
          k_top_edge[i][j] = 0.0
        if cv_type.edge == CVEdgeOrientationType.LEFT:
          k_left_edge[i][j] = 0.0
        if cv_type.edge == CVEdgeOrientationType.RIGHT:
          k_right_edge[i][j] = 0.0
        if cv_type.edge == CVEdgeOrientationType.BOTTOM:
          k_bottom_edge[i][j] = 0.0

      if cv_type.boundary == CVBoundaryType.CORNER:
        if cv_type.corner == CVCornerOrientationType.TOP_LEFT:
          k_top_edge[i][j] = 0.0
          k_left_edge[i][j] = 0.0
        if cv_type.corner == CVCornerOrientationType.TOP_RIGHT:
          k_top_edge[i][j] = 0.0
          k_right_edge[i][j] = 0.0
        if cv_type.corner == CVCornerOrientationType.BOTTOM_LEFT:
          k_bottom_edge[i][j] = 0.0
          k_left_edge[i][j] = 0.0
        if cv_type.corner == CVCornerOrientationType.BOTTOM_RIGHT:
          k_bottom_edge[i][j] = 0.0
          k_right_edge[i][j] = 0.0

  t_k_left_edge = tf.convert_to_tensor(k_left_edge, dtype=tf.float32)
  t_k_right_edge = tf.convert_to_tensor(k_right_edge, dtype=tf.float32)
  t_k_top_edge = tf.convert_to_tensor(k_top_edge, dtype=tf.float32)
  t_k_bottom_edge = tf.convert_to_tensor(k_bottom_edge, dtype=tf.float32)
  return t_k_left_edge, t_k_right_edge, t_k_top_edge, t_k_bottom_edge


def shift_tensor_right(
    x: tf.Tensor,
    padding_value: float = 0,
) -> tf.Tensor:
  t_right = tf.pad(x, [[0, 0], [1, 0]], constant_values=padding_value)
  return tf.boolean_mask(t_right, [True] * x.shape[1] + [False], axis=1)


def shift_tensor_left(
    x: tf.Tensor,
    padding_value: float = 0,
) -> tf.Tensor:
  t_left = tf.pad(x, [[0, 0], [0, 1]], constant_values=padding_value)
  return tf.boolean_mask(t_left, [False] + [True] * x.shape[1], axis=1)


def shift_tensor_up(
    x: tf.Tensor,
    padding_value: float = 0,
) -> tf.Tensor:
  t_up = tf.pad(x, [[0, 1], [0, 0]], constant_values=padding_value)
  return tf.boolean_mask(t_up, [False] + [True] * x.shape[0], axis=0)


def shift_tensor_down(
    x: tf.Tensor,
    padding_value: float = 0,
) -> tf.Tensor:
  t_down = tf.pad(x, [[1, 0], [0, 0]], constant_values=padding_value)
  return tf.boolean_mask(t_down, [True] * x.shape[0] + [False], axis=0)


def _half_cell_resistances(
    conductivity: np.ndarray, u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Returns the conduction resistance from a CV centre to each of its faces.

  Args:
    conductivity: conductivity of each CV in W/(m K). Non-conducting CVs (the
      exterior) carry zero and get a zero resistance, which the callers read as
      "this CV does not participate".
    u: CV extent along x in m.
    v: CV extent along y in m.

  Returns:
    Resistances in m^2 K/W towards a left/right face and towards a top/bottom
    face, both of the same shape as `conductivity`.
  """
  solid = conductivity > 0.0
  r_half_u = np.divide(0.5 * u, conductivity, out=np.zeros_like(u), where=solid)
  r_half_v = np.divide(0.5 * v, conductivity, out=np.zeros_like(v), where=solid)
  return r_half_u, r_half_v


def get_interface_conductance_tensors(
    oriented_conductivities: tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor],
    conductivity: np.ndarray,
    t_u: tf.Tensor,
    t_v: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
  r"""Returns flux-conservative conductances for each face of every CV.

  Conduction across a face is a property of the face, not of either CV that
  touches it: whatever one side gives up, the other has to take in. Building
  the coefficient from a single CV's own conductivity over its own full width
  breaks that as soon as the two CVs differ, because each side then computes a
  different flux for the same face. The conservative coefficient is the series
  resistance of the two half cells that meet there,

      g = 1 / (d_i / k_i + d_j / k_j)   [W/(m^2 K)]

  with d the distance from a CV centre to the shared face. For a uniform
  material on a uniform grid this reduces to k / (2 d_i) (i.e. k / u), so
  homogeneous regions are unchanged; it differs where the material or the cell
  size does, which is what makes an air-to-wall interface, or a non-uniform
  mesh, come out right.

  The heat balance multiplies these by the owner CV's own face area ($Vz$ or
  $Uz$), but two CVs only touch over the narrower of their widths,
  $A_f = \min(w_P, w_{N_f})\,z$. Where a half-width boundary CV meets a
  full-width CV (e.g. at a reentrant corner) the two would otherwise claim
  different contact areas, so the conductance is scaled by
  $\min(w_P, w_{N_f}) / w_P$ to make the product the same from either side.

  Faces that `get_oriented_conductivity_tensors` has already switched off stay
  off, so the topology of the stencil is not altered here.

  Args:
    oriented_conductivities: left, right, top and bottom conductivity tensors
      from `get_oriented_conductivity_tensors`, used as the face mask.
    conductivity: conductivity of each CV in W/(m K).
    t_u: CV extent along x in m.
    t_v: CV extent along y in m.

  Returns:
    Face conductances in W/(m^2 K) for the left, right, top and bottom faces.
  """
  u = np.asarray(t_u.numpy(), dtype=np.float32)
  v = np.asarray(t_v.numpy(), dtype=np.float32)
  conductivity = np.asarray(conductivity, dtype=np.float32)
  r_half_u, r_half_v = _half_cell_resistances(conductivity, u, v)

  def face(t_k_edge, r_self, w_self, shift_fn) -> tf.Tensor:
    """Returns one directional face conductance."""
    r_neighbour = shift_fn(
        tf.convert_to_tensor(r_self, dtype=tf.float32), padding_value=0.0
    ).numpy()
    w_neighbour = shift_fn(
        tf.convert_to_tensor(w_self, dtype=tf.float32), padding_value=0.0
    ).numpy()
    r_total = r_self + r_neighbour
    # A face is open only where the stencil already had it open and where the
    # neighbour conducts at all.
    active = (t_k_edge.numpy() > 0.0) & (r_neighbour > 0.0) & (r_total > 0.0)
    conductance = np.zeros_like(r_total)
    np.divide(1.0, r_total, out=conductance, where=active)
    # Scale to the shared width, so that multiplying by the owner's own face
    # area gives the area both CVs actually share.
    conductance *= np.minimum(w_self, w_neighbour) / w_self
    conductance[~active] = 0.0
    return tf.convert_to_tensor(conductance, dtype=tf.float32)

  # Each face conductance is paired with the shift that produces the neighbour
  # temperature it multiplies in the heat balance. A left/right face has the
  # width v (area Vz) and a top/bottom face the width u (area Uz).
  k_left, k_right, k_top, k_bottom = oriented_conductivities
  return (
      face(k_left, r_half_u, v, shift_tensor_right),
      face(k_right, r_half_u, v, shift_tensor_left),
      face(k_top, r_half_v, u, shift_tensor_down),
      face(k_bottom, r_half_v, u, shift_tensor_up),
  )


def get_exterior_surface_conductance_tensors(
    convection_coefficient_air: float,
    shape: tuple[int, int],
    boundary_cv_mapping: BoundaryCVMapping,
    conductivity: np.ndarray,
    t_u: tf.Tensor,
    t_v: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
  """Returns surface conductances that include the outer half cell.

  Handing the film coefficient to the heat balance on its own places the
  boundary CV's node on the exterior surface, which discards the conduction
  resistance of its outer half cell. Putting the two in series restores it,

      g = 1 / (d_i / k_i + 1 / h)   [W/(m^2 K)]

  Args:
    convection_coefficient_air: outside air convection coefficient in
      W/(m^2 K).
    shape: tensor shape, identical to the other tensors.
    boundary_cv_mapping: dict of boundary CVs.
    conductivity: conductivity of each CV in W/(m K).
    t_u: CV extent along x in m.
    t_v: CV extent along y in m.

  Returns:
    Surface conductances in W/(m^2 K) for the left, right, top and bottom
    faces, zero away from the boundary.
  """
  oriented_films = get_oriented_convection_coefficient_tensors(
      convection_coefficient_air, shape, boundary_cv_mapping
  )
  u = np.asarray(t_u.numpy(), dtype=np.float32)
  v = np.asarray(t_v.numpy(), dtype=np.float32)
  r_half_u, r_half_v = _half_cell_resistances(
      np.asarray(conductivity, dtype=np.float32), u, v
  )

  def surface(t_h, r_self) -> tf.Tensor:
    """Returns the film in series with the CV's outer half cell."""
    h = t_h.numpy()
    active = (h > 0.0) & (r_self > 0.0)
    r_film = np.zeros_like(h)
    np.divide(1.0, h, out=r_film, where=active)
    conductance = np.zeros_like(h)
    np.divide(1.0, r_self + r_film, out=conductance, where=active)
    conductance[~active] = 0.0
    return tf.convert_to_tensor(conductance, dtype=tf.float32)

  h_left, h_right, h_top, h_bottom = oriented_films
  return (
      surface(h_left, r_half_u),
      surface(h_right, r_half_u),
      surface(h_top, r_half_v),
      surface(h_bottom, r_half_v),
  )


def apply_exterior_temps(
    t_temps: tf.Tensor, temp_inf: float, t_exterior_temps_mask: tf.Tensor
) -> tf.Tensor:
  """Applies the temp_inf to all CVs that are masked as exterior."""
  t_exterior_temp = tf.fill(
      t_temps.shape, tf.constant(temp_inf, dtype=tf.float32)
  )
  return tf.where(t_exterior_temps_mask, t_exterior_temp, t_temps)


@gin.configurable
class TFSimulator(simulator.SimulatorFlexibleGeometries):
  """Tensor-based simulator that used matrix ops to update temps."""

  def __init__(
      self,
      building: building_py.Building,
      hvac: hvac_py.FloorPlanBasedHvac,
      weather_controller: weather_controller_py.WeatherController,
      time_step_sec: float,
      convergence_threshold: float,
      iteration_limit: int,
      iteration_warning: int,
      start_timestamp: pd.Timestamp,
      relative_convergence_threshold: float | None = 1e-6,
      relative_convergence_streak: int = 20,
  ):

    super().__init__(
        building,
        hvac,
        weather_controller,
        time_step_sec,
        convergence_threshold,
        iteration_limit,
        iteration_warning,
        start_timestamp,
        relative_convergence_threshold=relative_convergence_threshold,
        relative_convergence_streak=relative_convergence_streak,
    )

    # Get a mapping of all the boundary CVs that interface between interior
    # and extrior CVs. This mapping will be used to process boundary elements
    # iteratively.
    self._boundary_cv_mapping = get_cv_mapping(
        building.neighbors, position_criterion=CVPositionType.BOUNDARY
    )
    n_boundary_elements = len(self._boundary_cv_mapping)
    logging.info('Number of boundary CVs: %d', n_boundary_elements)
    # Get a binary mask that mark exterior CVs so that they will always be
    # assigned ambinent air temps.
    self._t_exerior_temps_mask = self._get_tensor_exterior_mask(building)
    n_exterior_elements = tf.math.count_nonzero(self._t_exerior_temps_mask)
    logging.info('Number of exterior CVs: %d', n_exterior_elements)

    n_elements = self.building.temp.shape[0] * self.building.temp.shape[1]
    n_interior_elements = n_elements - n_boundary_elements - n_exterior_elements
    logging.info('Number of interior CVs: %d', n_interior_elements)

    self._t_u, self._t_v = get_cv_dimension_tensors(
        self.building.cv_size_cm / 100.0,
        self._boundary_cv_mapping,
        self.building.temp.shape,
    )

    # The surface conductances only change when the weather-driven film
    # coefficient does, so keep only the most recent (h, tensors) pair to
    # avoid rebuilding across relaxation sweeps without unbounded growth.
    self._exterior_conductance_cache: (
        tuple[float, tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]] | None
    ) = None

    oriented_conductivities = get_oriented_conductivity_tensors(
        self.building.conductivity, self._boundary_cv_mapping
    )
    (
        self._t_conductivity_left_edge,
        self._t_conductivity_right_edge,
        self._t_conductivity_top_edge,
        self._t_conductivity_bottom_edge,
    ) = oriented_conductivities

    # Conduction across a face is a property of the face, so it is built from
    # the two half cells that meet there rather than from either CV alone.
    (
        self._t_face_conductance_left,
        self._t_face_conductance_right,
        self._t_face_conductance_top,
        self._t_face_conductance_bottom,
    ) = get_interface_conductance_tensors(
        oriented_conductivities,
        self.building.conductivity,
        self._t_u,
        self._t_v,
    )
    # radiative heat transfer addition
    self.include_radiative_heat_transfer = (
        building.include_radiative_heat_transfer
    )
    # self.interior_wall_mask = building.interior_wall_mask

    # interior mass addition
    self.include_interior_mass = building.include_interior_mass
    if self.include_interior_mass:
      self._initialize_interior_mass_tensors(building)

  def _get_exterior_surface_conductances(
      self, convection_coefficient: float
  ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """Returns the cached surface conductances for a film coefficient.

    `update_temperature_estimates` runs once per relaxation sweep, so these are
    cached on the coefficient that produced them rather than rebuilt each time.

    Args:
      convection_coefficient: outside air convection coefficient in W/(m^2 K).

    Returns:
      Surface conductances for the left, right, top and bottom faces.
    """
    if (
        self._exterior_conductance_cache is not None
        and self._exterior_conductance_cache[0] == convection_coefficient
    ):
      return self._exterior_conductance_cache[1]
    tensors = get_exterior_surface_conductance_tensors(
        convection_coefficient,
        self.building.temp.shape,
        self._boundary_cv_mapping,
        self.building.conductivity,
        self._t_u,
        self._t_v,
    )
    self._exterior_conductance_cache = (convection_coefficient, tensors)
    return tensors

  def _get_tensor_exterior_mask(
      self, building: building_py.Building
  ) -> tf.Tensor:
    """Returns a binary tensor mask of all CVs that are exterior = True."""
    exterior_cv_mapping = get_cv_mapping(
        building.neighbors, position_criterion=CVPositionType.EXTERIOR
    )
    exterior_mask = np.full(building.temp.shape, False)
    for i, j in exterior_cv_mapping:
      exterior_mask[i][j] = True
    return tf.convert_to_tensor(exterior_mask)

  def _initialize_interior_mass_tensors(
      self, building: building_py.FloorPlanBasedBuilding
  ) -> None:
    """Initializes tensors for interior mass calculations."""
    # Convert interior mass properties to tensors
    self._t_interior_mass_mask = tf.convert_to_tensor(
        building.interior_mass_mask, dtype=tf.bool
    )
    self._t_interior_mass_conductivity = tf.convert_to_tensor(
        building.interior_mass_conductivity, dtype=tf.float32
    )
    self._t_interior_mass_heat_capacity = tf.convert_to_tensor(
        building.interior_mass_heat_capacity, dtype=tf.float32
    )
    self._t_interior_mass_density = tf.convert_to_tensor(
        building.interior_mass_density, dtype=tf.float32
    )

    # Calculate t_0_mass = (rho_mass * C_mass * z^2) / (k_mass * delta_t)
    # z is the floor height in meters (characteristic length for heat exchange)
    z = building.floor_height_cm / 100.0

    # Compute t_0_mass for each CV (will be 0 where there's no interior mass)
    self._t_0_mass = tf.where(
        self._t_interior_mass_mask,
        (
            self._t_interior_mass_density
            * self._t_interior_mass_heat_capacity
            * z
            * z
        )
        / (self._t_interior_mass_conductivity * self._time_step_sec),
        tf.constant(0.0, dtype=tf.float32),
    )

  def update_interior_mass_temperatures(
      self, air_temperature_estimates: np.ndarray
  ) -> tuple[np.ndarray, float]:
    r"""Tensorized version of interior mass temperature update.

    Overrides the parent class's iterative implementation with a tensor-based
    approach for efficiency. The heat exchange occurs through the vertical
    direction (height z) of the control volume.

    Equations:
    --------------------
    After the air CV temperatures converge, update the interior mass
    temperatures using element-wise tensor operations:

    $$T_{\text{mass}} =
      \frac{T+t_{0,\text{mass}}\odot T_{\text{mass}}^{(-)}}{1+t_{0,\text{mass}}}
    $$

    where $\odot$ represents element-wise multiplication and the division is
    element-wise (broadcasting the scalar denominator).

    The temporal parameter tensor is defined as:

    $$t_{0,\text{mass},i,j} = \begin{cases}
    \frac{\rho_{\text{mass}}c_{\text{mass}}z^2}{k_{\text{mass}}\Delta t}
    & \text{if CV has interior mass} \\
    0 & \text{otherwise}
    \end{cases}$$

    This formulation is consistent with the air CV energy balance where the
    interior mass coupling term is $\frac{k_{\text{mass}} u v}{z}
    (T_{\text{mass},i,j} - T_{i,j})$.

    Nomenclature and Units:
    -----------------------
    - $T$: Converged air temperature tensor at new time step [K]
    - $T_{\text{mass}}$: Interior mass temperature tensor at new time step [K]
    - $T_{\text{mass}}^{(-)}$: Interior mass temperature tensor at previous
      time step [K]
    - $t_{0,\text{mass}}$: Temporal parameter tensor for interior mass
      [dimensionless]
    - $k_{\text{mass}}$: Thermal conductivity of interior mass
      [$\mathrm{W/(m \cdot K)}$]
    - $\rho_{\text{mass}}$: Density of interior mass [$\mathrm{kg/m^3}$]
    - $c_{\text{mass}}$: Specific heat capacity of interior mass
      [$\mathrm{J/(kg \cdot K)}$]
    - $z$: CV height (floor height), characteristic length for heat exchange
      [$\mathrm{m}$]
    - $\Delta t$: Time step [$\mathrm{s}$]

    Args:
      air_temperature_estimates: Current air temperature estimates for each CV.

    Returns:
      Tuple of (updated interior mass temperatures, maximum temperature change)
    """
    if not self.include_interior_mass:
      return self.building.interior_mass_temp.copy(), 0.0

    # Convert air temperatures to tensor
    t_air_temp = tf.convert_to_tensor(
        air_temperature_estimates, dtype=tf.float32
    )

    # Convert previous interior mass temperature to tensor
    t_temp_mass_prev = tf.convert_to_tensor(
        self.building.interior_mass_temp, dtype=tf.float32
    )

    # Calculate numerator: T + t_0_mass * T_mass^(-)
    numerator = tf.math.add(
        t_air_temp, tf.math.multiply(self._t_0_mass, t_temp_mass_prev)
    )

    # Calculate denominator: 1 + t_0_mass
    denominator = tf.math.add(
        tf.constant(1.0, dtype=tf.float32), self._t_0_mass
    )

    # Update interior mass temperature
    t_temp_mass_new = tf.math.divide(numerator, denominator)

    # Apply mask to only update where interior mass exists
    t_temp_mass_new = tf.where(
        self._t_interior_mass_mask, t_temp_mass_new, t_temp_mass_prev
    )

    # Calculate maximum change for convergence checking
    t_delta = tf.math.subtract(t_temp_mass_new, t_temp_mass_prev)
    max_delta = np.max(tf.math.abs(t_delta))

    # Return as numpy arrays
    return t_temp_mass_new.numpy(), max_delta

  def update_temperature_estimates(
      self,
      temperature_estimates: np.ndarray,
      ambient_temperature: float,
      convection_coefficient: float,
  ) -> tuple[np.ndarray, float]:
    r"""Iterates across all CVs and updates the temperature estimate.

    Corner and edge CVs are exposed to thermal exchange with the ambient air
    through convection. This tensorized implementation overrides the parent
    class's iterative approach for computational efficiency.

    Equations:
    --------------------
    The tensorized heat balance equation for air CV with interior mass
    coupling is:

    $$\begin{multline}
      T = \left[Q_x + Vz\left[\Gamma_1T_1 + \Gamma_{\infty,1}T_\infty +
        \Gamma_3T_3 + \Gamma_{\infty,3}T_\infty\right] \right. \\
      \left. + Uz\left[\Gamma_2T_2 + \Gamma_{\infty,2}T_\infty + \Gamma_4T_4 +
        \Gamma_{\infty,4}T_\infty\right] \right. \\
      \left. + K_{\text{mass}}UVz^{-1}T_{\text{mass}} + Q_{\text{lwx}} +
        \frac{C\rho UVz}{\Delta t}T^{(-)}\right] \\
      \cdot \left[Vz\left[\Gamma_1 + \Gamma_{\infty,1} + \Gamma_3 +
        \Gamma_{\infty,3}\right] +
        Uz\left[\Gamma_2 + \Gamma_{\infty,2} + \Gamma_4 +
        \Gamma_{\infty,4}\right] \right. \\
      \left. + K_{\text{mass}}UVz^{-1} +
        \frac{C\rho UVz}{\Delta t}\right]^{-1}
      \end{multline}$$

    The interior face conductances are the series resistance of the two half
    cells that meet at the face (`get_interface_conductance_tensors`), scaled
    to the width both CVs share:

    $$\Gamma_{1,3} = \left(\frac{U}{2K} + \frac{U_{1,3}}{2K_{1,3}}\right)^{-1}
      \frac{\min(V, V_{1,3})}{V}, \qquad
      \Gamma_{2,4} = \left(\frac{V}{2K} + \frac{V_{2,4}}{2K_{2,4}}\right)^{-1}
      \frac{\min(U, U_{2,4})}{U}$$

    When does $\min(\cdot)$ matter? Only at a reentrant corner. Everywhere
    else the two CVs sharing a face have the same width along it:

    ```text
      convex corner: min() not needed      reentrant corner: min() needed

         E   E   E   E                      E   E   E   E   E
         E   2 - 3 - 3                      E   E   E   N - 4
         E   |   |   |                      E   E   E   |   |
         E   3 - 4 - 4                      3 - 3 - 3 - P - 4

      2-3 along a wall: dx/2 / dx/2            P-N:  dx / dx/2
      3-4 behind it:    dx   / dx              P-3:  dx / dx/2

      E: exterior CV (T_amb)    2: corner CV (2 neighbors, 1/4 volume)
      3: edge CV (1/2 volume)   4: interior CV (4 neighbors, full size)
      N: edge CV truncated on its left    P: interior CV, full width
    ```

    A boundary CV is truncated only toward the ambient, so along a wall
    both edge CVs (or the corner and its edge) are half width, and across the
    wall the edge CV and the interior CV behind it are both full width. At a
    reentrant corner the exterior CV that truncates $N$ is only a diagonal
    neighbor of $P$, so $P$ stays a full interior CV while $N$ and the edge CV
    to its left are half width. Zoomed in (`....` = cut-away half):

    ```text
           +---------+----+----+
           |    E    |....| N  |      ====  shared, width dx/2
           +---------+~~~~+====+      ~~~~  P's face with no CV behind it
           |.........~         |
           +---------#    P    |      #     shared, width dx/2
           |    3    #         |
           +---------+---------+
    ```

    Seen from $P$ the face is $\delta_x z$, seen from $N$ it is
    $\delta_x z / 2$: without $\min(\cdot)$ the two disagree by 2x on the heat
    crossing it and energy is created or destroyed there. With it both use
    $\delta_x z / 2$. On a rectangular building $\min(w_P, w_N) = w_P$ on
    every face; the sb1 floor plan has about 1,200 such faces out of 2
    million.

    The `~` halves of $P$'s faces belong to no face conductance and $P$ has no
    ambient conductance, so they are adiabatic, although the building outline
    physically passes there. This is a geometric approximation, not a
    conservation error: drawing the two exterior walls through $P$ would cut
    $P$ to a 3/4 L-shaped CV with the same shared areas ($\delta_x z / 2$ to
    $N$ and to the edge CV, $\delta_x z$ to the two interior CVs) but a 1/4
    smaller volume and two exterior half faces instead of adiabatic ones
    (about 2.5% of the envelope conductance on sb1). One $(u, v)$ pair per CV
    cannot describe that L shape, which is why $P$ keeps its full size and
    $\min(\cdot)$ supplies the shared width face by face.

    In the tensors, $\Gamma_f$ is multiplied by the CV's own face area ($Vz$
    or $Uz$), so it carries the factor $\min(w_P, w_N)/w_P$ to turn that into
    the shared area.

    The exterior face conductances put the film in series with the outer
    half cell (`get_exterior_surface_conductance_tensors`):

    $$\Gamma_{\infty,1,3} = \left(\frac{1}{H} + \frac{U}{2K}\right)^{-1},
      \qquad
      \Gamma_{\infty,2,4} = \left(\frac{1}{H} + \frac{V}{2K}\right)^{-1}$$

    $\Gamma_f$ is zero on a face that opens onto the ambient and
    $\Gamma_{\infty,f}$ is zero on a face with a neighbor, so every face is
    counted exactly once. These replace the former owner-cell $K_fU^{-1}$ and
    bare film $H_f$, which made the two CVs sharing a face disagree on its
    flux wherever the materials differ.

    The shifted temperature tensors represent the neighboring CVs that each
    conductance couples to. The pairing follows `classify_cv`, which calls a
    CV LEFT when its $(i, j - 1)$ neighbor is missing and TOP when its
    $(i - 1, j)$ neighbor is missing:

    - $T_1$ = `shift_tensor_right(T)`, the left neighbor $(i, j - 1)$
    - $T_2$ = `shift_tensor_up(T)`, the bottom neighbor $(i + 1, j)$
    - $T_3$ = `shift_tensor_left(T)`, the right neighbor $(i, j + 1)$
    - $T_4$ = `shift_tensor_down(T)`, the top neighbor $(i - 1, j)$

    Nomenclature and Units:
    -----------------------
    - $T$: Air temperature tensor at new time step [K]
    - $T^{(-)}$: Air temperature tensor at previous time step [K]
    - $T_1, T_2, T_3, T_4$: Temperature tensors of neighboring CVs
      (left, bottom, right, top) [K]
    - $T_{\text{mass}}$: Interior mass temperature tensor [K]
    - $T_\infty$: Ambient temperature (scalar) [K]
    - $Q_x$: External heat source tensor [$\mathrm{W}$]
    - $Q_{\text{lwx}} = q_{\text{lwx}} \delta_x z$: Longwave radiative exchange
      tensor, the flux $q_{\text{lwx}}$ [$\mathrm{W/m^2}$] over the exposed
      wall face [$\mathrm{W}$]
    - $\Gamma_1, \Gamma_2, \Gamma_3, \Gamma_4$: Interior face conductance
      tensors for the faces paired with $T_1 \dots T_4$
      [$\mathrm{W/(m^2 \cdot K)}$]
    - $\Gamma_{\infty,1}, \dots, \Gamma_{\infty,4}$: Exterior face conductance
      tensors [$\mathrm{W/(m^2 \cdot K)}$]
    - $K$, $K_f$: Conductivity tensor of the CV and of its neighbor across
      face $f$ [$\mathrm{W/(m \cdot K)}$]
    - $H$: Exterior convection coefficient [$\mathrm{W/(m^2 \cdot K)}$]
    - $K_{\text{mass}}$: Interior mass conductivity tensor
      [$\mathrm{W/(m \cdot K)}$]
    - $U, V$: CV dimensions in x and y directions [$\mathrm{m}$]
    - $z$: CV height (floor height) [$\mathrm{m}$]
    - $C$: Specific heat capacity tensor [$\mathrm{J/(kg \cdot K)}$]
    - $\rho$: Density tensor [$\mathrm{kg/m^3}$]
    - $\Delta t$: Time step [$\mathrm{s}$]

    References:
    -----------
    - Equation 22 derived in go/smart-buildings-simulator-design, with the
      owner-cell $K_fU^{-1}$ and bare film $H_f$ replaced by the series
      conductances $\Gamma_f$ and $\Gamma_{\infty,f}$

    Args:
      temperature_estimates: Current temperature estimate for each CV, will be
        updated with new values.
      ambient_temperature: Current temperature in K of external air.
      convection_coefficient: Current wind convection coefficient (W/m2/K).

    Returns:
      Maximum difference in temperture_estimates across all CVs before and after
      operation.
    """

    def _get_input_tensors(
        building,
    ) -> tuple[
        tf.Tensor,
        tf.Tensor,
        tf.Tensor,
        tf.Tensor,
        tf.Tensor,
        tf.Tensor,
        tf.Tensor,
        tf.Tensor,
        tf.Tensor,
        tf.Tensor,
    ]:
      """Returns the input matrices as tensors."""
      # Convert a bunch of numpy arrays into TF tensors.
      t_temp = tf.convert_to_tensor(temperature_estimates, dtype=tf.float32)
      t_temp_old = tf.convert_to_tensor(temperature_estimates, dtype=tf.float32)
      t_temp_minus = tf.convert_to_tensor(building.temp, dtype=tf.float32)
      t_input_q = tf.convert_to_tensor(building.input_q, dtype=tf.float32)
      t_density = tf.convert_to_tensor(building.density, dtype=tf.float32)
      t_heat_capacity = tf.convert_to_tensor(
          building.heat_capacity, dtype=tf.float32
      )
      t_z = tf.constant(building.floor_height_cm / 100.0, dtype=tf.float32)
      if self.include_radiative_heat_transfer:
        t_ifa_inv = tf.convert_to_tensor(building.ifa_inv, dtype=tf.float32)
        # For radiative heat transfer, we need to combine interior wall and
        # interior mass temperatures if interior mass is enabled
        if self.include_interior_mass:
          interior_mask_all = (
              building.interior_wall_mask | building.interior_mass_mask
          )
          temperature_estimates_temp = np.zeros_like(temperature_estimates)
          temperature_estimates_temp[building.interior_mass_mask] = (
              building.interior_mass_temp[building.interior_mass_mask]
          )
          temperature_estimates_temp[building.interior_wall_mask] = (
              temperature_estimates[building.interior_wall_mask]
          )
          t_temp_interior_wall = tf.convert_to_tensor(
              temperature_estimates_temp[interior_mask_all], dtype=tf.float32
          )
        else:
          t_temp_interior_wall = tf.convert_to_tensor(
              temperature_estimates[building.interior_wall_mask],
              dtype=tf.float32,
          )
        # Ensure t_temp_interior_wall is a column vector for matrix
        # multiplication
        t_temp_interior_wall = tf.reshape(t_temp_interior_wall, [-1, 1])
      else:
        # Create minimal zero tensors with appropriate shapes
        # These won't be used when radiative heat transfer is disabled
        t_ifa_inv = tf.zeros((1, 1), dtype=tf.float32)  # Minimal shape
        t_temp_interior_wall = tf.zeros((1,), dtype=tf.float32)  # Minimal shape

      # Interior mass temperature tensor
      if self.include_interior_mass:
        t_temp_mass = tf.convert_to_tensor(
            building.interior_mass_temp, dtype=tf.float32
        )
      else:
        t_temp_mass = tf.zeros((1, 1), dtype=tf.float32)  # Minimal shape

      return (
          t_temp,
          t_temp_old,
          t_temp_minus,
          t_input_q,
          t_density,
          t_heat_capacity,
          t_z,
          t_ifa_inv,
          t_temp_interior_wall,
          t_temp_mass,
      )

    def _get_neighbor_temps(
        t_temp: tf.Tensor, ambient_temperature: float
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
      """Creates left, right, up, down neighbor temp matrices."""

      # Create shifted tensor to be able to evaluate neighbors in the equation.
      # shift_tensor_right moves column j - 1 into column j, so it holds the
      # left neighbor, and shift_tensor_left holds the right neighbor. This
      # matches `classify_cv`, which calls a CV LEFT when its j - 1 neighbor
      # is missing, and therefore the faces zeroed by
      # `get_oriented_conductivity_tensors`.
      t_temp_left = shift_tensor_right(
          t_temp, padding_value=ambient_temperature
      )

      t_temp_right = shift_tensor_left(
          t_temp, padding_value=ambient_temperature
      )

      t_temp_above = shift_tensor_down(
          t_temp, padding_value=ambient_temperature
      )

      t_temp_below = shift_tensor_up(t_temp, padding_value=ambient_temperature)

      return (t_temp_left, t_temp_right, t_temp_above, t_temp_below)

    def _get_denominator(
        t_k1_div_u: tf.Tensor,
        t_k3_div_u: tf.Tensor,
        t_convection_left_edge: tf.Tensor,
        t_convection_right_edge: tf.Tensor,
        t_convection_top_edge: tf.Tensor,
        t_convection_bottom_edge: tf.Tensor,
        t_vz: tf.Tensor,
        t_k2_div_v: tf.Tensor,
        t_k4_div_v: tf.Tensor,
        t_uz: tf.Tensor,
        t_density: tf.Tensor,
        t_heat_capacity: tf.Tensor,
        t_z: tf.Tensor,
        t_delta_t: tf.Tensor,
    ) -> tf.Tensor:
      """Returns the denominator matrix from Eqn 22 as a tensor."""

      # Compute conductivity/conduction transfer terms on the v-z surface.
      dt1 = tf.math.add(t_k1_div_u, t_k3_div_u)
      dt1 = tf.math.add(dt1, t_convection_left_edge)
      dt1 = tf.math.add(dt1, t_convection_right_edge)
      dt1 = tf.math.multiply(t_vz, dt1)

      # Compute conductivity/conduction transfer terms on the u-z surface.
      dt2 = tf.math.add(t_k2_div_v, t_k4_div_v)
      dt2 = tf.math.add(dt2, t_convection_bottom_edge)
      dt2 = tf.math.add(dt2, t_convection_top_edge)
      dt2 = tf.math.multiply(t_uz, dt2)

      # Create the thermal absorption (storage) term: C * rho * U * V * z / dt.
      dt3 = tf.math.multiply(t_density, self._t_u)
      dt3 = tf.math.multiply(dt3, self._t_v)
      dt3 = tf.math.multiply(dt3, t_heat_capacity)
      dt3 = tf.scalar_mul(t_z, dt3)
      dt3 = tf.math.divide(dt3, t_delta_t)

      # Add interior mass coupling term: K_mass * U * V / Z
      dt4 = tf.zeros_like(dt3)
      if self.include_interior_mass:
        dt4 = tf.math.multiply(self._t_interior_mass_conductivity, self._t_u)
        dt4 = tf.math.multiply(dt4, self._t_v)
        dt4 = tf.math.divide(dt4, t_z)

      # Sum up u-z, u-v surface transfer, absorption, and interior mass terms.
      t_denom = tf.math.add(dt1, dt2)
      t_denom = tf.math.add(t_denom, dt3)
      t_denom = tf.math.add(t_denom, dt4)
      return t_denom

    def _get_numerator(
        t_k1_div_u: tf.Tensor,
        t_k3_div_u: tf.Tensor,
        t_convection_left_edge: tf.Tensor,
        t_convection_right_edge: tf.Tensor,
        t_convection_top_edge: tf.Tensor,
        t_convection_bottom_edge: tf.Tensor,
        t_vz: tf.Tensor,
        t_k2_div_v: tf.Tensor,
        t_k4_div_v: tf.Tensor,
        t_uz: tf.Tensor,
        t_density: tf.Tensor,
        t_heat_capacity: tf.Tensor,
        t_z: tf.Tensor,
        t_delta_t: tf.Tensor,
        t_temp_left: tf.Tensor,
        t_temp_right: tf.Tensor,
        t_temp_above: tf.Tensor,
        t_temp_below: tf.Tensor,
        t_temp_inf: tf.Tensor,
        t_input_q: tf.Tensor,
        t_temp_minus: tf.Tensor,
        t_ifa_inv: tf.Tensor,
        t_temp_interior_wall: tf.Tensor,
        t_temp_mass: tf.Tensor,
    ) -> tf.Tensor:
      """Returns the numerator matrix from Eqn 22 as a tensor."""

      # Compute numerator's conductivity transfer terms.
      t_k1_div_u_temp_left = tf.math.multiply(t_k1_div_u, t_temp_left)
      t_k3_div_u_temp_right = tf.math.multiply(t_k3_div_u, t_temp_right)
      t_k2_div_v_temp_below = tf.math.multiply(t_k2_div_v, t_temp_below)
      t_k4_div_v_temp_above = tf.math.multiply(t_k4_div_v, t_temp_above)

      # Compute numerator's convection transfer terms.
      t_h_left_tinf = tf.math.scalar_mul(t_temp_inf, t_convection_left_edge)
      t_h_right_tinf = tf.math.scalar_mul(t_temp_inf, t_convection_right_edge)
      t_h_above_tinf = tf.math.scalar_mul(t_temp_inf, t_convection_top_edge)
      t_h_below_tinf = tf.math.scalar_mul(t_temp_inf, t_convection_bottom_edge)

      # Merge the conduction/convection transfer terms across the v-z surfaces.
      nt1 = tf.math.add(t_k1_div_u_temp_left, t_k3_div_u_temp_right)
      nt1 = tf.math.add(nt1, t_h_left_tinf)
      nt1 = tf.math.add(nt1, t_h_right_tinf)
      nt1 = tf.math.multiply(t_vz, nt1)

      # Merge the conduction/convection transfer terms across the u-z surfaces.
      nt2 = tf.math.add(t_k2_div_v_temp_below, t_k4_div_v_temp_above)
      nt2 = tf.math.add(nt2, t_h_below_tinf)
      nt2 = tf.math.add(nt2, t_h_above_tinf)
      nt2 = tf.math.multiply(t_uz, nt2)

      # Create the thermal absorption (storage) term:
      # C * rho * U * V * z / dt * T^(-).
      nt3 = tf.math.multiply(t_density, self._t_u)
      nt3 = tf.math.multiply(nt3, self._t_v)
      nt3 = tf.math.multiply(nt3, t_heat_capacity)
      nt3 = tf.scalar_mul(t_z, nt3)
      nt3 = tf.math.multiply(nt3, t_temp_minus)
      nt3 = tf.math.divide(nt3, t_delta_t)

      # add ratdative heat transfer sigma*ifa_inv@(T-)^4
      nt4 = tf.zeros_like(t_temp_minus)
      if self.include_radiative_heat_transfer:
        sigma = tf.constant(5.67e-8, dtype=tf.float32)
        t_temp_interior_wall_4 = tf.math.pow(t_temp_interior_wall, 4)
        # Ensure both tensors have the same dtype for matrix multiplication
        nt4_temp = tf.linalg.matmul(t_ifa_inv, t_temp_interior_wall_4)
        nt4_temp = tf.math.multiply(nt4_temp, sigma)

        # Use tensor_scatter_nd_update to update specific indices
        indices = tf.where(self.building.lwx_index >= 0)
        # Extract the specific elements from nt4_temp and flatten to match nt4
        # shape
        updates = tf.gather(
            tf.squeeze(
                nt4_temp
            ),  # Remove the extra dimension from [26,1] to [26]
            self.building.lwx_index[self.building.lwx_index >= 0],
        )
        nt4 = tf.tensor_scatter_nd_update(nt4, indices, updates)
        # The exchange is a heat flux in W/m^2; the balance is in W, so it is
        # applied over the exposed wall face of area delta_x * z, as in
        # `Simulator._get_interior_cv_temp_estimate`.
        t_face_area = tf.scalar_mul(
            t_z,
            tf.constant(self.building.cv_size_cm / 100.0, dtype=tf.float32),
        )
        nt4 = tf.scalar_mul(t_face_area, nt4)

      # Add interior mass coupling term: K_mass * U * V / Z * T_mass
      nt5 = tf.zeros_like(t_temp_minus)
      if self.include_interior_mass:
        nt5 = tf.math.multiply(self._t_interior_mass_conductivity, self._t_u)
        nt5 = tf.math.multiply(nt5, self._t_v)
        nt5 = tf.math.multiply(nt5, t_temp_mass)
        nt5 = tf.math.divide(nt5, t_z)

      # Add the u-z, u-v surface transfer, absorption, external source,
      #  and interior mass terms.
      t_numer = tf.math.add(nt1, nt2)
      t_numer = tf.math.add(t_numer, nt3)
      t_numer = tf.math.add(t_numer, t_input_q)
      t_numer = tf.math.add(t_numer, nt4)
      t_numer = tf.math.add(t_numer, nt5)
      return t_numer

    # Get the inputs to the equation as Tensors from the building.
    (
        t_temp,
        t_temp_old,
        t_temp_minus,
        t_input_q,
        t_density,
        t_heat_capacity,
        t_z,
        t_ifa_inv,
        t_temp_interior_wall,
        t_temp_mass,
    ) = _get_input_tensors(self.building)

    (
        t_convection_left_edge,
        t_convection_right_edge,
        t_convection_top_edge,
        t_convection_bottom_edge,
    ) = self._get_exterior_surface_conductances(convection_coefficient)

    # Create shifted tensor to be able to evaluate neighbors in the equation.
    t_temp_left, t_temp_right, t_temp_above, t_temp_below = _get_neighbor_temps(
        t_temp, ambient_temperature
    )

    # Get the ambinet temperature as a tensor.
    t_temp_inf = tf.constant(ambient_temperature, dtype=tf.float32)

    # Convert the timestep input to tensor.
    t_delta_t = tf.constant(self._time_step_sec, dtype=tf.float32)

    # Create surface area tensors: horizontal u or v x vertical z dim.
    t_uz = tf.scalar_mul(t_z, self._t_u)
    t_vz = tf.scalar_mul(t_z, self._t_v)

    # Face conductances, already reduced from the two half cells that meet at
    # each face, so they enter the balance directly.
    t_k1_div_u = self._t_face_conductance_left
    t_k3_div_u = self._t_face_conductance_right
    t_k2_div_v = self._t_face_conductance_bottom
    t_k4_div_v = self._t_face_conductance_top

    t_denom = _get_denominator(
        t_k1_div_u,
        t_k3_div_u,
        t_convection_left_edge,
        t_convection_right_edge,
        t_convection_top_edge,
        t_convection_bottom_edge,
        t_vz,
        t_k2_div_v,
        t_k4_div_v,
        t_uz,
        t_density,
        t_heat_capacity,
        t_z,
        t_delta_t,
    )

    # Calculate the numerator terms
    t_numer = _get_numerator(
        t_k1_div_u,
        t_k3_div_u,
        t_convection_left_edge,
        t_convection_right_edge,
        t_convection_top_edge,
        t_convection_bottom_edge,
        t_vz,
        t_k2_div_v,
        t_k4_div_v,
        t_uz,
        t_density,
        t_heat_capacity,
        t_z,
        t_delta_t,
        t_temp_left,
        t_temp_right,
        t_temp_above,
        t_temp_below,
        t_temp_inf,
        t_input_q,
        t_temp_minus,
        t_ifa_inv,
        t_temp_interior_wall,
        t_temp_mass,
    )

    # Finally, perform an elementwise division - not a matrix inversion.
    t_temperature_estimates = tf.math.divide(t_numer, t_denom)

    # The tensor operation potentially altered the exterior air conditions,
    # so we need to reset exterior CVs to the exterior air conditioners.
    t_temperature_estimates = apply_exterior_temps(
        t_temperature_estimates, t_temp_inf, self._t_exerior_temps_mask
    )

    t_delta = tf.math.subtract(t_temperature_estimates, t_temp_old)

    # Note: Interior mass temperatures are updated by the parent class's
    # finite_differences_timestep() method after this function returns.
    # Do NOT update them here to avoid double-updating.

    return t_temperature_estimates.numpy(), np.max(tf.math.abs(t_delta))
