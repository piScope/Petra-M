"""Assemble mesh visualization data."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from petram.mfem_config import get_use_parallel
from petram.mesh.mesh_utils.extended_connectivity import EntityMap, get_extended_connectivity
from petram.mesh.mesh_utils.sampling import Entity, sample_refined_entities

if TYPE_CHECKING:
    from petram.mesh.mesh_utils.extended_connectivity import Mesh


CellData = dict[str, np.ndarray | dict[str, np.ndarray]]
Dataset = tuple[np.ndarray, dict[str, np.ndarray], CellData, list[EntityMap | None], None]
default_refine = 5


def expand_attributes(
    attrs: np.ndarray | dict[int, int], indices: Sequence[int] | np.ndarray, npt: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Select attributes in entity order and repeat them for each sampled point.
    """
    if isinstance(attrs, dict):
        selected = np.asarray([attrs[i] for i in indices])
    else:
        selected = attrs[np.asarray(indices, dtype=int)]
    return selected, np.repeat(selected, npt)


def _xyz(points: np.ndarray) -> np.ndarray:
    """
    Pad lower-dimensional viewer coordinates as in the original readers.
    """
    if points.shape[1] == 3:
        return points
    return np.hstack((points, np.zeros((len(points), 3 - points.shape[1]))))


def extract_mesh_data_1D(mesh: Mesh) -> Dataset:
    """
    Collect linear segments by attribute and boundary vertices in mesh order.
    """
    points = np.vstack([mesh.GetVertexArray(i) for i in range(mesh.GetNV())])
    attrs = mesh.GetAttributeArray()
    indices = np.argsort(attrs, kind="stable")
    cells = {
        "line": np.array([mesh.GetElementVertices(i) for i in indices]),
        "vertex": np.array([mesh.GetBdrElementVertices(i) for i in range(mesh.GetNBE())]),
    }
    cell_data = {
        "line": {"physical": attrs[indices]},
        "vertex": {"physical": np.array([mesh.GetBdrAttribute(i) for i in range(mesh.GetNBE())])},
    }
    if not hasattr(mesh, "extended_connectivity"):
        get_extended_connectivity(mesh)
    return _xyz(points), cells, cell_data, [None, None], None


def extract_mesh_data(mesh: Mesh, refine: int | None = 1) -> Dataset:
    """
    Select a serial visualization reader by dimension and nodal geometry.
    """
    if get_use_parallel():
        from mfem.par import ParMesh
        assert not isinstance(mesh, ParMesh), "mesh data must be processed in serial"

    dim = mesh.Dimension()
    if mesh.GetNodalFESpace() is not None and refine != 1:
        readers = {
            1: extract_refined_curvedmesh_data_1d,
            2: extract_refined_curvedmesh_data_2d,
            3: extract_refined_curvedmesh_data_3d,
        }
        return readers[dim](mesh, refine)
    if dim == 1:
        return extract_mesh_data_1D(mesh)
    points, table, cells, cell_data = _surface_data(mesh, None)
    loops = populate_plotdata(mesh, table, cells, cell_data)
    return points, cells, cell_data, loops, None


def _surface_data(
    mesh: Mesh, refine: int | None
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], CellData]:
    """
    Group triangles before quads and map mesh vertices to their first sample.
    A level of None here selects linear vertices.
    """
    if mesh.Dimension() == 2:
        entity = "element"
        attrs = mesh.GetAttributeArray()
        vertices = [mesh.GetElement(i).GetVerticesArray() for i in range(mesh.GetNE())]
    else:
        entity = "boundary"
        attrs = mesh.GetBdrAttributeArray()
        vertices = [mesh.GetBdrElement(i).GetVerticesArray() for i in range(mesh.GetNBE())]

    sizes = np.array([len(v) for v in vertices])
    cells = {}
    cell_data = {}
    groups = []
    samples = []
    corners = []
    offset = 0
    for name, width in (("triangle", 3), ("quad", 4)):
        indices = np.flatnonzero(sizes == width)
        if not len(indices):
            continue
        group = np.vstack([vertices[i] for i in indices])
        groups.append(group.ravel())
        cells[name] = group
        if refine is None:
            cell_data[name] = {"physical": attrs[indices]}
            continue

        points, refined, edges = sample_refined_entities(
            mesh, indices, entity, refine, return_connectivity=True
        )
        npt = len(points) // len(indices)
        selected, point_attrs = expand_attributes(attrs, indices, npt)
        samples.append(points.astype(np.float32, copy=False))
        cells[name + "_x"] = refined + offset
        cells[name + "_xe"] = edges + offset
        cell_data[name] = {"physical": selected}
        cell_data[name + "_x"] = {"physical": point_attrs}

        # Only corners occur in a single subcell of a refined triangle or quad.
        first = refined[:len(refined) // len(indices)]
        local = np.flatnonzero(np.bincount(first.ravel()) == 1)
        corners.append((offset + np.arange(len(indices))[:, None] * npt + local).ravel())
        offset += len(points)

    unique, first, inverse = np.unique(
        np.concatenate(groups), return_index=True, return_inverse=True
    )
    table = np.full(unique.max() + 1, -1, dtype=int)
    if refine is None:
        table[unique] = np.arange(len(unique))
        points = np.vstack([mesh.GetVertexArray(i) for i in unique])
    else:
        table[unique] = np.concatenate(corners)[first]
        points = np.vstack(samples)
        cell_data = {"X_refined_face": points, **cell_data}

    start = 0
    for name in ("triangle", "quad"):
        if name in cells:
            group = cells[name]
            cells[name] = inverse[start:start + group.size].reshape(group.shape)
            start += group.size
    return _xyz(points), table, cells, cell_data


def _refined_lines(
    mesh: Mesh,
    indices: Sequence[int] | np.ndarray,
    entity: Entity,
    attrs: np.ndarray | dict[int, int],
    refine: int,
    cells: dict[str, np.ndarray],
    cell_data: CellData,
) -> np.ndarray:
    """
    Add the line connectivity, point coordinates and physical tags.
    """
    points, lines, _ = sample_refined_entities(
        mesh, indices, entity, refine, return_connectivity=True
    )
    _, point_attrs = expand_attributes(attrs, indices, len(points) // len(indices))
    cells["line_x"] = lines
    cell_data["line_x"] = {"physical": point_attrs}
    points = points.astype(np.float32, copy=False)
    cell_data["X_refined_edge"] = points
    return points


def extract_refined_curvedmesh_data_1d(mesh: Mesh, refine: int | None = None) -> Dataset:
    """
    Collect refined segments and retain the viewer's original vertex prefix.
    """
    if refine is None:
        refine = default_refine
    cells = {}
    cell_data = {}
    vertices = [np.tile(np.vstack(mesh.GetVertexArray()), (mesh.GetNV(), 1))]
    if mesh.GetNE():
        points = _refined_lines(
            mesh, range(mesh.GetNE()), "element", mesh.GetAttributeArray(),
            refine, cells, cell_data
        )
        vertices.append(points)
        cell_data["X_refined_edge"] = _xyz(points)
    loops = populate_plotdata(mesh, np.arange(mesh.GetNV()), cells, cell_data)
    return _xyz(np.vstack(vertices)), cells, cell_data, loops, None


def extract_refined_curvedmesh_data_2d(mesh: Mesh, refine: int | None = None) -> Dataset:
    """
    Collect refined 2D elements and boundary segments.
    """
    if refine is None:
        refine = default_refine
    points, table, cells, cell_data = _surface_data(mesh, refine)
    if mesh.GetNBE():
        _refined_lines(
            mesh, range(mesh.GetNBE()), "boundary", mesh.GetBdrAttributeArray(),
            refine, cells, cell_data
        )
    loops = populate_plotdata(mesh, table, cells, cell_data)
    return points, cells, cell_data, loops, None


def extract_refined_curvedmesh_data_3d(mesh: Mesh, refine: int | None = None) -> Dataset:
    """
    Collect refined boundary faces and extended-connectivity edges.
    """
    if refine is None:
        refine = default_refine
    points, table, cells, cell_data = _surface_data(mesh, refine)
    loops = populate_plotdata(mesh, table, cells, cell_data)
    lines = mesh.extended_connectivity["line2edge"]
    if lines:
        indices = np.hstack(list(lines.values()))
        attrs = dict(zip(indices, cell_data["line"]["physical"]))
        _refined_lines(mesh, indices, "edge", attrs, refine, cells, cell_data)
    return points, cells, cell_data, loops, None


def populate_plotdata(
    mesh: Mesh,
    table: np.ndarray,
    cells: dict[str, np.ndarray],
    cell_data: CellData,
) -> list[EntityMap | None]:

    if not hasattr(mesh, 'extended_connectivity'):
        get_extended_connectivity(mesh)

    ndim = mesh.Dimension()
    ec = mesh.extended_connectivity

    cell_data['line'] = {}
    cell_data['vertex'] = {}
    l2e = ec['line2edge']
    v2v = ec['vert2vert']

    kedge = []

    if mesh.Dimension() >= 2:
        method = mesh.GetEdgeVertices
    else:
        method = mesh.GetElementVertices

    if len(l2e) > 0:
        # kedge = np.array(sum([[key]*len(l2e[key]) for key in l2e], [])).astype(int)
        kedge = np.hstack([[key]*len(l2e[key])
                          for key in l2e]).astype(int, copy=False)
        iverts = np.vstack([method(ie)
                            for key in l2e for ie in l2e[key]])
    else:
        iverts = np.atleast_1d([]).astype(int)
    cells['line'] = table[iverts]
    cell_data['line']['physical'] = np.array(kedge)

    kvert = np.asarray([key for key in v2v], dtype=int)
    iverts = np.asarray([v2v[key] for key in v2v], dtype=int)

    cells['vertex'] = table[iverts]
    cell_data['vertex']['physical'] = kvert
    if ndim == 3:
        l_s_loop = [ec['surf2line'], ec['vol2surf']]
    elif ndim == 2:
        l_s_loop = [ec['surf2line'], None]
    else:
        l_s_loop = [None, None]

    return l_s_loop
