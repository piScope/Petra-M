"""
Sample physical points and refined connectivity on one MFEM geometry.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from petram.mfem_config import get_use_parallel

if TYPE_CHECKING:
    from petram.mesh.mesh_utils.extended_connectivity import Mesh

Entity = Literal["element", "boundary", "face", "edge"]
RefinedData = tuple[np.ndarray, np.ndarray, np.ndarray]


def sample_refined_entities(
    mesh: Mesh,
    indices: Sequence[int] | np.ndarray,
    entity: Entity,
    refine: int | None = None,
    *,
    return_connectivity: bool = False,
) -> np.ndarray | RefinedData:
    """
    Sample entities of one base geometry in the supplied index order.

    Use a uniform subdivision count or each transformation's order plus two.
    Optional cells and edges address the concatenated float64 coordinates.

    indices should all correspond to the same geometry type (SEGMENT, TRIANGLE, 
    SQUARE, TETRAHEDRON, or CUBE).

    Empty local selections return coordinates of shape (0, mesh.SpaceDimension()).
    Requesting connectivity requires at least one index.
    """
    if len(indices) == 0:
        if return_connectivity:
            raise ValueError("Connectivity requires a nonempty selection")
        return np.empty((0, mesh.SpaceDimension()))

    if get_use_parallel():
        import mfem.par as mfem
    else:
        import mfem.ser as mfem

    transform = {
        "element": mesh.GetElementTransformation,
        "boundary": mesh.GetBdrElementTransformation,
        "face": mesh.GetFaceTransformation,
        "edge": mesh.GetEdgeTransformation,
    }[entity]
    geometry = (mfem.Geometry.SEGMENT if entity == "edge"
                else transform(indices[0]).GetGeometryType())
    matrix = mfem.DenseMatrix()
    coordinates = []
    cells = []
    edges = []
    offset = 0
    previous = None
    for index in indices:
        mapping = transform(index)
        level = mapping.Order() + 2 if refine is None else refine
        if level != previous:
            reference = mfem.GlobGeometryRefiner.Refine(geometry, level)
            rule = reference.RefPts
            if return_connectivity:
                width = mfem.Geometries.GetVertices(geometry).GetNPoints()
                local_cells = np.asarray(reference.RefGeoms.ToList(), dtype=int).reshape(-1, width)
                local_edges = np.asarray(reference.RefEdges.ToList(), dtype=int).reshape(-1, 2)
            previous = level

        mapping.Transform(rule, matrix)
        coordinates.append(matrix.GetDataArray().T.copy())
        if return_connectivity:
            shifted = local_cells + offset
            if geometry == mfem.Geometry.PYRAMID:
                # MFEM pads tetrahedra within a refined pyramid with -1.
                shifted[local_cells == -1] = -1
            cells.append(shifted)
            edges.append(local_edges + offset)
            offset += len(coordinates[-1])

    points = np.concatenate(coordinates)
    if return_connectivity:
        return points, np.concatenate(cells), np.concatenate(edges)
    return points

