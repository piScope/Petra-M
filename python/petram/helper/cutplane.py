"""
Parse cut-plane expressions and construct point clouds for mesh slices.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from petram.mesh.mesh_utils.extended_connectivity import Mesh


class CutPlaneParameters(TypedDict):
    origin: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    x: tuple[float, float, float]
    y: tuple[float, float, float]


class _XY(tuple):
    def __call__(self, value):
        return (0, 0, 1., -value)


class _YZ(tuple):
    def __call__(self, value):
        return (1, 0, 0., -value)


class _ZX(tuple):
    def __call__(self, value):
        return (0, 1., 0., -value)


def process_abcd(abcd_txt, ns, parent_widget=None):
    ll = {"YZ": _YZ((1, 0, 0., 0)),
          "XY": _XY((0., 0, 1., 0)),
          "ZX": _ZX((0., 1, 0., 0)),
          "yz": _YZ((1, 0, 0., 0)),
          "xy": _XY((0., 0, 1., 0)),
          "zx": _ZX((0., 1, 0., 0)), }
    # add all combinations
    ll["ZY"] = ll["YZ"]
    ll["zy"] = ll["YZ"]
    ll["YX"] = ll["XY"]
    ll["yx"] = ll["XY"]
    ll["XZ"] = ll["ZX"]
    ll["xz"] = ll["ZX"]

    abcd_value = eval(abcd_txt, ll, ns)

    lens = [1, 1, 1, 1]
    for i in range(4):
        try:
            lens[i] = len(abcd_value[i])
        except TypeError:
            pass
    num_planes = max(lens)
    planes = [None]*4

    for i in range(4):
        if lens[i] == 1:
            planes[i] = [abcd_value[i]]*num_planes
        elif lens[i] == num_planes:
            planes[i] = abcd_value[i]
        else:
            if parent_widget is not None:
                import wx
                import ifigure.widgets.dialog as dialog
                msg = 'a, b, c, d has to have the same lenght when multiple planes are defined'
                wx.CallAfter(
                    dialog.showtraceback,
                    parent=parent_widget,
                    txt='Can not determin planes',
                    title='Error',
                    traceback=msg)
            return None
    return planes


def find_cp_pc_parameter(
    mesh: Mesh,
    abcd: Sequence[float] | np.ndarray,
    e1: ArrayLike,
    gsize: float | Sequence[float] | None = None,
    gcount: int | Sequence[int] = 100,
    origin: ArrayLike | None = None,
    attrs: Iterable[int] | None = None,
) -> CutPlaneParameters | None:
    """
    Project mesh vertices onto ax + by + cz + d = 0 and derive a sampling grid.

    The projected e1 sets the first axis. Return None for an empty intersection.
    """
    from petram.mfem_config import use_parallel
    if use_parallel:
        import mfem.par as mfem
    else:
        import mfem.ser as mfem

    v = mfem.Vector()
    mesh.GetVertices(v)
    sdim = mesh.SpaceDimension()
    dim = mesh.Dimension()
    vv = v.GetDataArray().copy()

    vv = vv.reshape(sdim, -1)
    if sdim == 3:
        pass
    elif sdim == 2:
        vv = np.vstack([vv, vv[:1, :]*0])
    else:
        assert False, "1D mesh is not supported"

    norm = np.array(abcd[:3])
    norm = norm/np.sqrt(np.sum(norm**2))

    if sdim == 3 and dim == 3:
        # flag elements which are on the plane
        flag = np.zeros(mesh.GetNV(), dtype=bool)
        for iele, f in enumerate(mesh.IsElementOnPlaneArray(*abcd)):
            if not f:
                continue
            flag[mesh.GetElementVertices(iele)] = True
    else:
        flag = np.ones(mesh.GetNV(), dtype=bool)
    points = np.transpose(vv[:, flag])

    p1 = np.sum(points*abcd[:3], 1)+abcd[3]
    dd = np.sqrt(np.sum(np.array(abcd[:3])**2))
    p1 = p1/dd
    points = points - norm.reshape(3)*p1.reshape(-1, 1)

    e2 = np.cross(norm, e1)
    e1 = np.cross(e2, norm)
    e1 = e1 / np.sqrt(np.sum(e1**2))
    e2 = e2 / np.sqrt(np.sum(e2**2))

    if len(points) == 0:
        return None

    origin = points[0] if origin is None else np.array(origin)

    x = np.sum((points-origin)*e1, -1)
    y = np.sum((points-origin)*e2, -1)

    xmax = np.max(x)
    xmin = np.min(x)
    ymax = np.max(y)
    ymin = np.min(y)

    dx = xmax-xmin
    dy = ymax-ymin

    if gsize is None:
        try:
            gsize1 = dx/(gcount[0]-1)
            gsize2 = dx/(gcount[1]-1)
        except:
            gsize1 = max(dx/(gcount-1), dy/(gcount-1))
            gsize2 = gsize1
    else:
        try:
            gsize1 = gsize[0]
            gsize2 = gsize[1]
        except:
            gsize1 = gsize
            gsize2 = gsize

    return {"origin": origin, "e1": e1, "e2": e2,
            "x": (xmin, xmax, gsize1), "y": (ymin, ymax, gsize2)}


def generate_pc_from_cpparam(
    origin: ArrayLike | None = None,
    e1: ArrayLike | None = None,
    e2: ArrayLike | None = None,
    x: Sequence[float] | None = None,
    y: Sequence[float] | None = None,
) -> np.ndarray:
    """
    Build an (ny, nx, 3) array from the plane axes and grid ranges.
    """
    xmin, xmax, xsize = x
    ymin, ymax, ysize = y
    xx = np.linspace(xmin, xmax, int((xmax-xmin)/xsize))
    yy = np.linspace(ymin, ymax, int((ymax-ymin)/ysize))

    XX, YY = np.meshgrid(xx, yy)
    e1 = np.atleast_2d(e1)
    e2 = np.atleast_2d(e2)
    pc = np.array(origin) + e1*XX.reshape(-1, 1) + e2*YY.reshape(-1, 1)
    pc = pc.reshape(len(yy), len(xx), 3)
    return pc
