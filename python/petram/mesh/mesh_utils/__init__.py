"""Mesh connectivity, selection and visualization utilities."""

from petram.mesh.mesh_utils.extended_connectivity import (
    distribute_shared_entity,
    bdr_loop,
    find_edge_corner,
    find_corner,
    get_extended_connectivity,
    get_reverse_connectivity,
    vol2line,
    line2vol,
    line2surf,
)
from petram.mesh.mesh_utils.finders import (
    find_element,
    find_element_ctr,
    find_entity_boundaries,
    find_connected_entities,
    find_connected_boundaries,
    find_perimeter,
    find_exterior_adjacent_domains,
    find_boundary_normal,
    FaceOf,
    EdgeOf,
    PointOf,
    NeighborFaceOf,
    CommonEdgeOf,
)
from petram.mesh.mesh_utils.sampling import sample_refined_entities
from petram.mesh.mesh_utils.vertex_analysis import (
    connect_edge_components,
    check_planarity,
    find_circle_center_radius,
    find_rectangle_corners,
)
from petram.mesh.mesh_utils.vis_dataset import populate_plotdata

__all__ = [
    "distribute_shared_entity",
    "bdr_loop",
    "find_edge_corner",
    "find_corner",
    "get_extended_connectivity",
    "get_reverse_connectivity",
    "vol2line",
    "line2vol",
    "line2surf",
    "find_element",
    "find_element_ctr",
    "find_entity_boundaries",
    "find_connected_entities",
    "find_connected_boundaries",
    "find_perimeter",
    "find_exterior_adjacent_domains",
    "find_boundary_normal",
    "FaceOf",
    "EdgeOf",
    "PointOf",
    "NeighborFaceOf",
    "CommonEdgeOf",
    "sample_refined_entities",
    "connect_edge_components",
    "check_planarity",
    "find_circle_center_radius",
    "find_rectangle_corners",
    "populate_plotdata",
]
