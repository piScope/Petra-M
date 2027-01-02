"""Query mesh entities using existing connectivity."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike

from petram.mesh.mesh_utils.extended_connectivity import _face_domains

if TYPE_CHECKING:
    from petram.mesh.mesh_utils.extended_connectivity import Mesh

Selection = int | Sequence[int] | np.ndarray
Attributes = Iterable[int]


def find_element(
    mesh: Mesh, use_bdr: bool, attrs: Selection | set[int] | Literal["all"]
) -> np.ndarray:
    """
    Return local element or boundary element indices in mesh order.
    """
    attributes = mesh.GetBdrAttributeArray() if use_bdr else mesh.GetAttributeArray()
    if isinstance(attrs, str) and attrs == 'all':
        return np.arange(len(attributes))
    if isinstance(attrs, set):
        attrs = list(attrs)
    return np.flatnonzero(np.isin(attributes, attrs))


def find_element_ctr(
    mesh: Mesh,
    idx: Sequence[int] | np.ndarray,
    bdr: bool,
    *,
    transform: Callable[[np.ndarray], ArrayLike] | None = None,
) -> np.ndarray:
    """
    Average the vertices of each selected element in input order.
    Apply the optional coordinate transform to each vertex before averaging.
    """
    if len(idx) == 0:
        return np.empty((0, mesh.SpaceDimension()))

    vertices = mesh.GetBdrElementVertices if bdr else mesh.GetElementVertices
    get_vertex = mesh.GetVertexArray
    if transform is None:
        points = [[get_vertex(i) for i in vertices(k)] for k in idx]
    else:
        points = [[transform(get_vertex(i)) for i in vertices(k)] for k in idx]
    return np.mean(points, axis=1)


def _selected_incidence(
    mesh: Mesh, attrs: Attributes, dim: int
) -> dict[int, set[int]]:
    """
    Group selected entities by boundary ID, counting each incidence once.
    """
    key = {1: 'line2vert', 2: 'surf2line', 3: 'vol2surf'}[dim]
    table = mesh.extended_connectivity[key]
    if table is None:
        return {}

    pairs = {(attr, bdr) for attr in attrs for bdr in table.get(attr, ())}
    if hasattr(mesh, 'GetComm'):
        pairs = set().union(*mesh.GetComm().allgather(pairs))

    owners = defaultdict(set)
    for attr, bdr in pairs:
        owners[bdr].add(attr)
    return owners


def find_entity_boundaries(
    mesh: Mesh, attrs: Attributes, dim: int
) -> tuple[list[int], list[int]]:
    """
    Return sorted exterior and internal boundary IDs relative to the selection.
    """
    owners = _selected_incidence(mesh, attrs, dim)
    exterior = sorted(k for k, group in owners.items() if len(group) == 1)
    internal = sorted(k for k, group in owners.items() if len(group) > 1)
    return exterior, internal


def find_connected_entities(
    mesh: Mesh, attrs: Attributes, dim: int
) -> list[list[int]]:
    """
    Group selected attributes joined through entities of dimension dim - 1.
    """
    from scipy.cluster.hierarchy import DisjointSet

    selected = set(attrs)
    components = DisjointSet(selected)
    for group in _selected_incidence(mesh, selected, dim).values():
        members = iter(group)
        first = next(members)
        for other in members:
            components.merge(first, other)
    return sorted(sorted(group) for group in components.subsets())


def find_connected_boundaries(mesh: Mesh, boundary_attrs: Attributes) -> list[list[int]]:
    """
    Group boundary attributes by shared lines in 3D or vertices in 2D.
    """
    return find_connected_entities(mesh, boundary_attrs, mesh.Dimension() - 1)


def find_perimeter(mesh: Mesh, surface_attrs: Attributes) -> list[int]:
    """
    Return the perimeter line IDs of a group of surfaces, excluding seams.
    """
    exterior, _ = find_entity_boundaries(mesh, surface_attrs, dim=2)
    return exterior


def _selected_side(
    domains: tuple[int, ...], selected: set[int] | None
) -> int | None:
    """
    Return the unique selected side, even when both cells have the same tag.
    """
    sides = [i for i, attr in enumerate(domains)
             if selected is None or attr in selected]
    return sides[0] if len(sides) == 1 else None


def find_exterior_adjacent_domains(
    mesh: Mesh, boundary_attrs: Attributes, domain_attrs: Attributes | None = None
) -> set[int]:
    """
    Collect the domain on the selected side of each boundary element.
    All ranks participate and reject missing or ambiguous sides together.
    """
    selected = None if domain_attrs is None else set(domain_attrs)
    adjacent = set()
    if hasattr(mesh, 'GetComm'):
        mesh.ExchangeFaceNbrData()
    for i in find_element(mesh, True, list(boundary_attrs)):
        face = mesh.GetBdrElementEdgeIndex(i)
        domains = _face_domains(mesh, face)
        side = _selected_side(domains, selected)
        adjacent.add(None if side is None else domains[side])

    if hasattr(mesh, 'GetComm'):
        adjacent = set().union(*mesh.GetComm().allgather(adjacent))
    if None in adjacent:
        raise ValueError('Expected exactly one selected domain side per boundary element')
    return adjacent


def find_boundary_normal(
    mesh: Mesh, bdr_element_id: int, domain_attrs: Attributes | None = None
) -> np.ndarray:
    """
    Return the outward unit normal at a local boundary element's center.
    For a shared face, use the neighbor data exchanged during mesh loading.
    This query does not perform collective communication.
    """
    from petram.mfem_config import use_parallel
    if use_parallel:
        import mfem.par as mfem
    else:
        import mfem.ser as mfem

    if mesh.Dimension() != mesh.SpaceDimension() or mesh.Dimension() not in (2, 3):
        raise ValueError('Expected a full-dimensional 2D or 3D mesh')
    face, orientation = mesh.GetBdrElementFace(bdr_element_id)
    selected = None if domain_attrs is None else set(domain_attrs)
    side = _selected_side(_face_domains(mesh, face), selected)
    if side is None:
        raise ValueError('Expected exactly one selected domain side for the normal')

    trans = mesh.GetBdrElementTransformation(bdr_element_id)
    trans.SetIntPoint(mfem.Geometries.GetCenter(trans.GetGeometryType()))
    normal = mfem.Vector(mesh.SpaceDimension())
    mfem.CalcOrtho(trans.Jacobian(), normal)
    vector = normal.GetDataArray().copy()
    # MFEM face orientation is outward from element 1. Odd orientations
    # reverse it, as does selecting element 2 instead of element 1.
    if orientation % 2 != side:
        vector *= -1
    return vector / np.linalg.norm(vector)


#
#  FaceOf, EdgeOf, PointOf
#
#  Note: don't convert kwargs to mesh=None, since it provides are
#        safe-separation between args and kwargs.
#


def FaceOf(*args: Selection, **kwargs: Mesh) -> list[int]:

    mesh = kwargs.pop('mesh', None)
    vols = list(np.atleast_1d(args).flatten())
    ec = mesh.extended_connectivity['vol2surf']
    if ec is None:
        return []
    return list(set(sum([list(ec[k]) for k in vols], [])))


def EdgeOf(*args: Selection, **kwargs: Mesh) -> list[int]:

    mesh = kwargs.pop('mesh', None)
    faces = list(np.atleast_1d(args).flatten())
    ec = mesh.extended_connectivity['surf2line']
    if ec is None:
        return []
    return list(set(sum([list(ec[k]) for k in faces], [])))


def PointOf(*args: Selection, **kwargs: Mesh) -> list[int]:

    mesh = kwargs.pop('mesh', None)
    edges = list(np.atleast_1d(args).flatten())
    ec = mesh.extended_connectivity['line2vert']
    if ec is None:
        return []
    return list(set(sum([list(ec[k]) for k in edges], [])))


def NeighborFaceOf(*args: Selection, **kwargs: Mesh) -> list[int]:

    # return Neighboring Face
    mesh = kwargs.pop('mesh', None)
    faces = list(np.atleast_1d(args).flatten())
    s2l = mesh.extended_connectivity['surf2line']
    e1 = EdgeOf(faces, mesh=mesh)
    neighbor = [k for k in s2l if len(
        np.intersect1d(EdgeOf(k, mesh=mesh), e1)) != 0]
    neighbor = [k for k in neighbor if not k in faces]
    return neighbor


def CommonEdgeOf(
    faces1: Selection, faces2: Selection, **kwargs: Mesh
) -> list[np.integer]:

    # common edge of face group 1 and 2
    mesh = kwargs.pop('mesh', None)
    f1 = EdgeOf(faces1, mesh=mesh)
    f2 = EdgeOf(faces2, mesh=mesh)
    return list(np.intersect1d(f1, f2))
