'''
   utility routines
'''
import os
import json
import numpy as np
import resource
from petram.mfem_config import use_parallel
import petram.debug
dprint1, dprint2, dprint3 = petram.debug.init_dprints('Utils')

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem


def file_write(fid, *args):
    txt = ' '.join([str(x) for x in args])
    print(txt)
    fid.write(txt + "\n")


def print_mem(myid=0):
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("memory usage (" + str(myid) + "): " + str(mem))


def set_array_attribute(v, base, suffix, values):
    for s, vv in zip(suffix, values):
        v[base + s] = vv
    return v


def txt2indexlist(txt):
    try:
        return [int(x) for x in txt.split(',')]
    except:
        raise ValueError("can not convert text to index list")


def eval_expression(expr, mesh, battr, ind_vars, ns, use_dom=False):
    '''
    example:
        expr = 'x', or 'sin(x)'
        ibdry = 3 (boundary attribute number)
        ind_vars ['x', 'y', 'z']
    '''
    def _do_eval(code, verts):
        l = {n: verts[k] for k, n in enumerate(ind_vars)}
        return eval(code, ns, l)

    if use_dom:
        get_array = mesh.GetDomainArray
        get_element = mesh.GetElement
    else:
        get_array = mesh.GetBdrArray
        get_element = mesh.GetBdrElement

    ibdr = get_array(battr)

    code = compile(expr, '<string>', 'eval')

    iverts = np.stack([get_element(i).GetVerticesArray() for i in ibdr])
    locs = np.stack([np.stack([mesh.GetVertexArray(k) for k in ivert])
                     for ivert in iverts])
    data = np.stack([np.stack([_do_eval(code, mesh.GetVertexArray(k))
                               for k in ivert])
                     for ivert in iverts])
    return locs, data


def eval_expr(model, engine, expr, battrs, phys=None):
    '''
    expr = expression to evaluate
    battrs = list of boundary attribute
    '''
    from petram.model import Bdry

    if phys is None:
        phys = model['Phys'][list(model['Phys'])[0]]
    else:
        phys = model['Phys'][phys]

    ret = {}
    mesh = engine.get_mesh()
    engine.assign_sel_index(phys)

    use_dom = (phys.dim == 2 or phys.dim == 1)
    ns = phys._global_ns
    battrs = list(np.atleast_1d(eval(battrs, ns, {})).flatten().astype(int))

    for m in phys.walk():
        for battr in battrs:
            ind_vars = m.get_independent_variables()
            ret[battr] = eval_expression(
                expr, mesh, battr, ind_vars, ns, use_dom=use_dom)
    return ret


def eval_sol(sol, battrs, dim=0):
    mesh = sol.FESpace().GetMesh()
    ibdr = np.hstack([mesh.GetBdrArray(battr) for battr in battrs])
    if len(ibdr) == 0:
        return None, None
    iverts = np.stack([mesh.GetBdrElement(i).GetVerticesArray() for i in ibdr])
    locs = np.stack([np.stack([mesh.GetVertexArray(k) for k in ivert])
                     for ivert in iverts])

    data = sol.GetNodalValues(dim)
    data = data[iverts.flatten()].reshape(iverts.shape)

    return locs, data


def eval_loc(sol, battrs):
    mesh = sol.FESpace().GetMesh()
    ibdr = np.hstack([mesh.GetBdrArray(battr) for battr in battrs])
    if len(ibdr) == 0:
        return None, None
    iverts = np.stack([mesh.GetBdrElement(i).GetVerticesArray() for i in ibdr])
    locs = np.stack([np.stack([mesh.GetVertexArray(k) for k in ivert])
                     for ivert in iverts])
    return locs


def get_pkg_datafile(pkg, *path):
    '''
    return package data

    ex) get_pkg_datafile(petram.geom, 'icon', 'line.png')
    '''
    file = getattr(pkg, '__file__')
    root = os.path.abspath(os.path.dirname(file))
    return os.path.join(os.path.dirname(root), 'data', *path)


def get_evn_petram_root():
    petram = os.getenv("PetraM")
    return petram


def get_evn_twopiroot():
    petram = os.getenv("TwoPiRoot")
    return petram


def config_file_path():
   # if piScope is not installd TwoPiRoot should be set
    petram = get_evn_twopiroot()
    if petram is None:
        from ifigure.ifigure_config import rcdir as petram

    path = os.path.join(petram, "petram_config")

    return path


def get_user_config():
    # Define your data as a Python dictionary
    default_repos = [{"name": "piScope",
                      "url": "https://api.github.com/orgs/piScope/repos"},]

    default_data = {
        "version": 1,
        "cluster_access": "No",
        "addon_access": "none",
        "repos": default_repos,
    }

    path = config_file_path()
    if not os.path.exists(path):
        config = update_user_config(default_data)
        return config

    with open(path, "r") as json_file:
        config = json.load(json_file)
        # if config version is old, overwrite with default config data
        if config["version"] != default_data["version"]:
            update_user_config(default_data)
            config = default_data
    return config


def update_user_config(config):
    path = config_file_path()
    try:
        # if it is is possible save it to the file system
        with open(path, "w") as json_file:
            json.dump(config, json_file, indent=4)
    except:
        pass
    return config


def check_config_yesno(param, default_value="No"):
    config = get_user_config()
    if param not in config:
        config[param] = default_value
        update_user_config(config)

    return config[param].upper() == "YES"


def check_config(param, default_value):
    config = get_user_config()
    if param not in config:
        config[param] = default_value
        update_user_config(config)

    return config[param]


def check_cluster_access():
    return check_config_yesno("cluster_access")


def check_addon_access():
    return check_config("addon_access", "none")


''''
 pv (paired value) handling (used in processing GUI data)
'''


def pv_get_gui_value(mm, paired_var):
    '''
    return value for GUI panel
    '''
    mfem_physroot = mm.get_root_phys().parent
    paired_var = mm.paired_var
    if paired_var is not None:
        try:
            var_s = mfem_physroot[paired_var[0]].dep_vars
            name1 = var_s[paired_var[1]]
            model1 = paired_var[0]
        except BaseException:
            paired_var = None

    if paired_var is None:
        names = mm.get_root_phys().dep_vars
        if len(names) > 0:
            name1 = names[0]
        else:
            name1 = ""
        model1 = mm.get_root_phys().name()
    var = name1 + " ("+model1 + ")"
    return var, paired_var


def pv_from_gui_value(mm, value):
    '''
    return paired_var from GUI input
    '''
    mfem_physroot = mm.get_root_phys().parent
    names, pnames, pindex = mfem_physroot.dependent_values(
        include_disabled=True)

    if len(value) == 0:
        # v[0] could be '' if object is based to a tree.
        idx = 0
    else:
        tmp = str(value).split("(")[0].strip()
        if tmp in names:
            idx = names.index(tmp)
        else:
            idx = 0

    if len(pnames) == 0:
        return None
    paired_var = (pnames[idx], pindex[idx])
    return paired_var


def pv_panel_param(mm, label):
    '''
    panel value for paired_var
    '''
    from wx import CB_READONLY
    mfem_physroot = mm.get_root_phys().parent
    names, pnames, _pindex = mfem_physroot.dependent_values(
        include_disabled=True)
    names = [n+" ("+p + ")" for n, p in zip(names, pnames)]

    ll1 = [label, "S", 4,
           {"style": CB_READONLY, "choices": names}]
    return ll1


''''
 pm (paired model) handling (used in processing GUI data)
'''


def pm_get_gui_value(mm, paired_model):
    '''
    return value for GUI panel
    '''
    mfem_physroot = mm.get_root_phys().parent

    paired_model = mm.paired_model
    if paired_model not in mfem_physroot:
        model1 = mm.get_root_phys().name()
        paired_model = None
    else:
        model1 = paired_model
    return model1, paired_model


def pm_from_gui_value(mm, value):
    '''
    return paired_model from GUI input
    '''
    mfem_physroot = mm.get_root_phys().parent
    names = [x.name() for x in mfem_physroot.get_children()]

    if len(names) == 0:
        return None

    if len(value) == 0:
        # v[0] could be '' if object is based to a tree.
        idx = 0
    else:
        if value in names:
            idx = names.index(value)
        else:
            idx = 0

    paired_model = names[idx]
    return paired_model


def pm_panel_param(mm, label):
    '''
    panel value for paired_var
    '''
    from wx import CB_READONLY
    mfem_physroot = mm.get_root_phys().parent
    names = [x.name() for x in mfem_physroot.get_children()]

    ll1 = [label, "S", 4,
           {"style": CB_READONLY, "choices": names}]
    return ll1


#
#  path expansion utilities
#
PATH_KEYWORDS_HELP = (
    '~ and environment variables are expanded.\n'
    '{petram}=$PetraM, {mfem}=PyMFEM, {home}=home directory,\n'
    '{model}=project file directory, {source}=General model source directory.')


def expand_model_path(path, model):
    """
    Expand input-path keywords without changing the saved expression.
    """
    path = os.path.expanduser(os.path.expandvars(path))
    if '{mfem}' in path:
        import mfem
        path = path.replace('{mfem}', os.path.dirname(
            os.path.dirname(mfem.__file__)))
    if '{petram}' in path:
        path = path.replace('{petram}', os.getenv('PetraM'))
    if '{home}' in path:
        path = path.replace('{home}', os.path.expanduser('~'))
    if '{model}' in path:
        path = path.replace('{model}', str(model.model_path))
    if '{source}' in path:
        source = model['General'].model_source
        if not source:
            raise ValueError('General.model_source is empty; cannot resolve {source}: '
                             + path)
        source = os.path.abspath(
            os.path.expanduser(os.path.expandvars(source)))
        path = os.path.abspath(path.replace('{source}', source))
    return path

#
#  setup_figure
#


def setup_figure(fig, fig2, *, view_only=False, ipage=0):
    """
    Set up a solution figure, or copy the view into the current 3D axes.
    """
    if not view_only:
        fig.nsec(1)
        fig.threed('on')

    isec = fig.isec()
    fig.property(fig.get_axes(iaxes=isec), 'axis', False)
    fig.get_page(0).set_nomargin(True)
    fig.property(fig.get_page(ipage), 'bgcolor', 'white')

    aspect = fig2.property(
        fig2.get_axes() if view_only else fig2.get_axes(0), 'aspect')
    fig.property(fig.get_axes(iaxes=isec) if view_only else fig.get_axes(0),
                 'aspect', aspect)

    xlim = fig2.xlim()
    ylim = fig2.ylim()
    zlim = fig2.zlim()
    fig.xlim(xlim)
    fig.ylim(ylim)
    fig.zlim(zlim)

    orientation = fig2.view()
    if orientation is not None:
        elev, azim, up = orientation
        fig.view(elev, azim, up.copy())

    fig.view('noclip')
    fig.view('viewzoom')
