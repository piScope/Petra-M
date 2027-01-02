"""Assemble mesh visualization data."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from petram.mesh.mesh_utils.extended_connectivity import get_extended_connectivity

if TYPE_CHECKING:
    from petram.mesh.mesh_utils.extended_connectivity import EntityMap, Mesh


def populate_plotdata(
    mesh: Mesh,
    table: np.ndarray,
    cells: dict[str, np.ndarray],
    cell_data: dict[str, np.ndarray | dict[str, np.ndarray]],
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

    iedge2bb = None  # is it used?
    return l_s_loop
