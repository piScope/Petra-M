import numpy as np

from petram.mesh.mesh_utils.vertex_analysis import (
    connect_pairs,
    connect_pairs2,
    find_circle_center_radius,
)


def find_cp_pc_parameter(mesh, abcd, e1, gsize=None, gcount=100, origin=None, attrs=None):
    '''
    make cut-plane point_clund

    cp is defined by norm (a, b, c) and d as ax+by+cz+d = 0
    e1 is one axes on cp
    e2 is computed automatically

    gsize : grid size

    '''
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
    '''
    val =  vv[0, :]*abcd[0] + vv[1,:]*abcd[1] + vv[2,:]*abcd[2] + abcd[3]
    for iele in range(mesh.GetNE()):
        inodes = mesh.GetElementVertices(iele)
        f = val[inodes]
        
        if np.all(f > 0) or np.all(f < 0):
            continue

        if attrs is not None and not (mesh.GetAttribute(iele) in attrs):
            continue
        
        flag[mesh.GetElementVertices(iele)] = True
    '''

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


def generate_pc_from_cpparam(origin=None, e1=None, e2=None, x=None, y=None):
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

