"""Query mesh entities using existing connectivity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from petram.mesh.mesh_utils.extended_connectivity import Mesh

Selection = int | Sequence[int] | np.ndarray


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
