"""
Vertex analysis:
  Analyze mesh vertices and check their connectivity, planarity alignment,
  circular and rectangular shape detection.
  The modulus works only on vertices, no Mesh object is accessed.
Order mesh edges and analyze vertex coordinates using NumPy.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


EdgePairs = Iterable[Sequence[int]]
Component = tuple[list[int], bool]


def _edge_components(
    vertex_pairs: EdgePairs, order: Literal["canonical", "first_edge", "last_edge"]
) -> list[Component]:
    """
    Walk unbranched components. Only the start and direction depend on order.
    """
    neighbors = defaultdict(list)
    for a, b in vertex_pairs:
        if a == b:
            raise ValueError("An edge cannot join a vertex to itself")
        if b in neighbors[a]:
            raise ValueError("Duplicate undirected edge")
        neighbors[a].append(b)
        neighbors[b].append(a)
        if len(neighbors[a]) > 2 or len(neighbors[b]) > 2:
            raise ValueError("Branching edges do not form a chain or loop")

    # First-edge traversal is for signed loops. Otherwise visit endpoints
    # before degree-two vertices, so an open chain always starts at an end.
    starts = neighbors if order == "first_edge" else sorted(
        neighbors, key=lambda v: (len(neighbors[v]), v)
    )
    components = []
    visited = set()
    for start in starts:
        if start in visited:
            continue
        adjacent = neighbors[start]
        if order == "first_edge":
            current = adjacent[0]
        elif order == "last_edge":
            current = adjacent[-1]
        else:
            current = min(adjacent)

        path = [start]
        visited.add(start)
        while current != start:
            previous = path[-1]
            path.append(current)
            visited.add(current)
            adjacent = neighbors[current]
            if len(adjacent) == 1:
                break
            current = adjacent[1] if adjacent[0] == previous else adjacent[0]
        components.append((path, current == start))
    return components


def connect_edge_components(vertex_pairs: EdgePairs) -> list[Component]:
    """
    Return (vertex IDs, closed) for each chain or loop without repeating a vertex.
    Start at the smaller endpoint, or the smallest loop ID toward its smaller
    neighbor. Input edge order and direction do not affect the result.
    """
    return _edge_components(vertex_pairs, "canonical")


def connect_pairs(ll: EdgePairs) -> list[int] | list[list[int]]:
    """
    Preserve the first directed edge and explicit closure for signed loops.
    """
    loops = []
    for path, closed in _edge_components(ll, "first_edge"):
        if not closed:
            raise ValueError("Expected a closed loop")
        loops.append(path + [path[0]])
    return loops[0] if len(loops) == 1 else loops


def connect_pairs2(ll: EdgePairs) -> list[list[int]]:
    """
    Preserve the legacy chain order and last incident edge at a loop start.
    """
    return [path for path, _ in _edge_components(ll, "last_edge")]


def check_planarity(points: ArrayLike, normal: ArrayLike, *, tolerance: float) -> bool:
    """
    Check distances to the plane through the first sample with the given unit normal.
    """
    points = np.asarray(points, dtype=float)
    distances = (points - points[0]) @ normal
    return bool(np.all(np.abs(distances) <= tolerance))


def find_circle_center_radius(
    vertices: ArrayLike, normal: ArrayLike, *, tolerance: float | None = None
) -> tuple[np.ndarray, float]:
    """
    Fit a circle to a planar 3D rim and optionally bound the radial error.
    """
    points = np.asarray(vertices, dtype=float)
    if len(points) < 3:
        raise ValueError("A circle needs three noncollinear vertices")
    normal = np.asarray(normal, dtype=float)
    length = np.linalg.norm(normal)
    if length == 0:
        raise ValueError("The plane normal cannot be zero")
    normal = normal / length
    # Use the coordinate axis least aligned with the normal to form a basis.
    axis = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    axis /= np.linalg.norm(axis)
    basis = np.stack((axis, np.cross(normal, axis)))
    origin = points.mean(axis=0)
    xy = (points - origin) @ basis.T
    # Centering the squared distances eliminates the constant in the circle equation.
    squared = np.sum(xy**2, axis=1)
    offset, _, rank, _ = np.linalg.lstsq(2 * xy, squared - squared.mean(), rcond=None)
    if rank < 2:
        raise ValueError("A circle needs three noncollinear vertices")
    center = origin + offset @ basis
    radii = np.linalg.norm(points - center, axis=1)
    radius = float(radii.mean())
    if tolerance is not None and np.max(np.abs(radii - radius)) > tolerance:
        raise ValueError("The rim exceeds the radial tolerance")
    return center, radius


def find_rectangle_corners(
    vertices: ArrayLike, *, distance_tol: float, angle_tol: float
) -> list[int]:
    """
    Return four cyclic corner indices in a planar loop with implicit closure.
    Use physical distances and angular deviations in radians.
    """
    points = np.asarray(vertices, dtype=float)
    if len(points) < 4:
        raise ValueError("A rectangle needs four corners")
    steps = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(steps, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Repeated consecutive vertices")
    directions = steps / lengths[:, None]
    turns = np.linalg.norm(directions - np.roll(directions, 1, axis=0), axis=1)
    corners = np.flatnonzero(turns > 2 * np.sin(angle_tol / 2))
    if len(corners) != 4:
        raise ValueError("Expected four straight sides")

    edges = np.roll(points[corners], -1, axis=0) - points[corners]
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths == 0) or np.any(np.abs(lengths[:2] - lengths[2:]) > distance_tol):
        raise ValueError("Expected equal, nonzero opposite sides")
    axes = edges / lengths[:, None]
    dots = np.sum(axes * np.roll(axes, 1, axis=0), axis=1)
    if np.any(np.abs(dots) > np.sin(angle_tol)):
        raise ValueError("Adjacent sides must be perpendicular")

    # A sequence of small turns can still drift away from the side.
    for start, end, axis in zip(corners, np.roll(corners, -1), axes):
        if end < start:
            end += len(points)
        offsets = points[np.arange(start, end + 1) % len(points)] - points[start]
        along = offsets @ axis
        distances = np.linalg.norm(offsets - along[:, None] * axis, axis=1)
        if np.any(np.diff(along) <= 0) or np.any(distances > distance_tol):
            raise ValueError("Side vertices must follow the straight segment")
    return corners.tolist()
