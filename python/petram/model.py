
'''

 Model tree using OrderedDict.

 This is meant to be a generic layer

'''
from abc import ABC
from collections import OrderedDict
import traceback
from collections.abc import MutableMapping
import importlib
import importlib.util
import json
import six
import os
import numpy as np
import weakref
from weakref import WeakKeyDictionary

from functools import reduce

from petram.namespace_mixin import NS_mixin, NSRef_mixin
from petram.helper import versioned_saved_model

def validate_sel(value, obj, w):
    if hasattr(obj, '_global_ns'):
        g = obj._global_ns
    else:
        g = {}

    l = {"remaining": [], "all": []}
    try:
        value = eval(value, g, l)
        return True
    except:
        return False


_BOUNDARY_SELECTION_KEYWORDS = {
    'remaining': 'remaining',
    'all': 'all',
    'internal_bdr': 'internal_bdr',
    'interior_bdr': 'internal_bdr',
    'exterior_bdr': 'exterior_bdr',
    'external_bdr': 'exterior_bdr',
}


def validate_sel2(value, obj, w):
    if hasattr(obj, '_global_ns'):
        g = obj._global_ns
    else:
        g = {}

    l = {name: [] for name in _BOUNDARY_SELECTION_KEYWORDS}
    try:
        value = eval(value, g, l)
        return True
    except:
        return False


def convert_sel_txt(txt: str, g: dict) -> list[int] | list[str]:
    """
    Keep the first occurrence of each numeric ID in selection order.
    Return the canonical spelling of a selection keyword in a single-entry list.
    """
    keyword = txt.strip()
    if keyword in _BOUNDARY_SELECTION_KEYWORDS:
        return [_BOUNDARY_SELECTION_KEYWORDS[keyword]]
    if not keyword:
        return []
    return list(dict.fromkeys(int(x) for x in np.atleast_1d(eval(txt, g))))


class Restorable(object):
    def __init__(self):
        self._requires_restoration = False

    def __setstate__(self, state):
        self.__dict__ = state
        self._requires_restoration = True

    def __getattribute__(self, item):
        if item == '_contents':
            if self._requires_restoration:
                self._requires_restoration = False
                self._restore(self._restoration_data)
                self._restoration_data = None
        return object.__getattribute__(self, item)

    def _restore(self, restoration_data):
        raise NotImplementedError(
            "you must specify the _restore method with the Restorable type")


class RestorableOrderedDict(ABC, MutableMapping, Restorable, object):
    def __init__(self, *args, **kwargs):
        self._contents = OrderedDict(*args, **kwargs)
        Restorable.__init__(self)

    def __setstate__(self, state):
        try:
            Restorable.__setstate__(self, {
                '_contents': OrderedDict(),
                '_restoration_data': state[0],
            })
            self._parent = None
            attributes = dict(state[1])
            self._saved_attributes = frozenset(attributes)
            for attr, value in attributes.items():
                setattr(self, attr, value)
        except:
            traceback.print_exc()

    def retired_attributes(self):
        return ()

    def __getstate__(self):
        retired = self.retired_attributes()
        st = [(x, self.__dict__[x])
              for x in self.__dict__ if not x.startswith('_') and x not in retired]

        # Note:
        #   we save _sel_index so that model_proc.pmfm has this
        #   informaiton, this way, evaluator does not need to re-run
        #   assign_sel_index, which requires loading base mesh (which is slow)

        if hasattr(self, '_sel_index'):
            st.append(('_sel_index', self._sel_index))

        return [(key, value) for key, value in self._contents.items()], st

    def _restore(self, restoration_data):
        for (key, value) in restoration_data:
            self._contents[key] = value
            value._parent = self

    def __getitem__(self, item):
        if (isinstance(item, list) or
                isinstance(item, tuple)):
            keys = [self]+list(item)
            return reduce(lambda x, y: x[y], keys)
        elif item is None:
            raise KeyError
        elif item.find('.') != -1:
            items = item.split('.')
            keys = [self]+list(items)
            return reduce(lambda x, y: x[y], keys)
        else:
            return self._contents[item]

    def __setitem__(self, key, value):
        self._contents[key] = value
        value._parent = self

    def __delitem__(self, key):
        del self._contents[key]

    def __iter__(self):
        return iter(self._contents)

    def __len__(self):
        return len(self._contents)

    def __repr__(self):
        return """RestorableOrderedDict{}""".format(repr(self._contents))


class Hook(object):
    def __init__(self, names):
        self.names = names


class ModelDict(WeakKeyDictionary):
    '''
    Weak reference dictionary using Model Object (unhashable) as key
    '''

    def __init__(self, root):
        WeakKeyDictionary.__init__(self)
        self.root = weakref.ref(root)

    def __setitem__(self, key, value):
        hook = key.get_hook()
        return WeakKeyDictionary.__setitem__(self, hook, value)

    def __getitem__(self, key):
        hook = key.get_hook()
        return WeakKeyDictionary.__getitem__(self, hook)

    def __iter__(self):
        return [reduce(lambda x, y: x[y], [self.root()] + hook().names)
                for hook in self]


class Model(RestorableOrderedDict):
    can_delete = True
    has_2nd_panel = True
    has_3rd_panel = False
    _has_4th_panel = False
    mustbe_firstchild = False
    always_new_panel = True
    can_rename = False
    unique_child = False
    extra_diagnostic_print = False
    accepts_attribute_version = False
    # Detached nodes use current defaults. Only the model root persists a version.
    saved_data_version = versioned_saved_model.CURRENT_VERSION
    _schema_version_established = False
    _compatibility_findings = ()
    # Python factories assign fields directly. JSON and pickle record explicit names.
    _saved_attributes = None
    compatibility_steps = {}

    @classmethod
    def fancy_menu_name(cls):
        return cls.__name__.split('_')[-1]

    @classmethod
    def fancy_tree_name(cls):
        return cls.fancy_menu_name()

    def __init__(self, **kwargs):
        super(Model, self).__init__()
        self._parent = None
        self._hook = None

        if not hasattr(self, 'init_attr'):
            self.init_attr = True
            saved_version = versioned_saved_model.take_construction_version(self)
            version = kwargs.pop('attribute_version', None)
            if version is None:
                version = saved_version
            self.update_attribute_set(kw=kwargs, version=version)
            if saved_version is not None and saved_version < versioned_saved_model.CURRENT_VERSION:
                self.update_attribute_set()

    @property
    def has_4th_panel(self):
        # return self.has_3rd_panel and self._has_4th_panel
        return self._has_4th_panel

    def get_info_str(self):
        return ""

    def get_datasource_path(self):
        """
        Return the external input path to protect during export, or None.
        """
        return None

    relocatable_input_attribute = None
    relocatable_input_is_directory = False

    def get_hook(self):
        if not hasattr(self, '_hook'):
            self._hook = None
        if self._hook is not None:
            return self._hook
        olist = [self]
        o = self
        while o._parent is not None:
            o = o._parent
            olist.append(o)
        names = [o.name() for o in olist]
        self._hook = Hook(names)
        return self._hook

    def __repr__(self):
        return self.__class__.__name__+'('+self.name()+':'+','.join(list(self)) + ')'

    def __eq__(self, x):
        try:
            if id(self.root()) != id(x.root()):
                return False
            return x.fullpath() == self.fullpath()
        except:
            return False

    @classmethod
    def get_compatibility_steps(cls):
        """
        Gather class-local steps in target order, with base classes first on ties.
        """
        steps = [
            (target, outputs, translate)
            for owner in reversed(cls.__mro__)
            for target, (outputs, translate) in vars(owner).get('compatibility_steps', {}).items()
        ]
        return sorted(steps, key=lambda step: step[0])

    def attribute_set(self, v):
        v['enabled'] = True
        v['sel_readonly'] = False
        v['sel_index'] = []
        v['_sel_index'] = []
        if (hasattr(self, 'sel_index') and
                not hasattr(self, 'sel_index_txt')):
            v['sel_index_txt'] = ', '.join([str(x) for x in self.sel_index])
        elif not hasattr(self, 'sel_index_txt'):
            v['sel_index_txt'] = ''
        else:
            v['sel_index_txt'] = ''
        return v

    def process_sel_index(self, choice=None, internal_bdr=None):
        try:
            arr = convert_sel_txt(self.sel_index_txt, self._global_ns)
            self.sel_index = arr
        except:
            assert False, "failed to convert "+self.sel_index_txt

        if len(self.sel_index) == 1 and self.sel_index[0] == 'remaining':
            self._sel_index = []
            return None
        elif len(self.sel_index) == 1 and self.sel_index[0] == 'all':
            self._sel_index = list(choice)
            return -1
        elif self.sel_index == ['internal_bdr']:
            assert internal_bdr is not None, "Internal bdr is not defined"
            self._sel_index = internal_bdr
        elif self.sel_index == ['exterior_bdr']:
            assert choice is not None and internal_bdr is not None, "Exterior bdr is not defined"
            internal = set(internal_bdr)
            self._sel_index = [attr for attr in choice if attr not in internal]
            return self._sel_index
        elif len(self.sel_index) == 0:
            self._sel_index = []
        elif self.sel_index[0] == '':
            self._sel_index = []
        else:
            self._sel_index = [int(i) for i in self.sel_index]
        if choice is not None:
            ret = np.array(self._sel_index)
            ret = [int(x) for x in ret[np.isin(ret, choice)]]
            self._sel_index = ret

        return self._sel_index

    def get_attribute_defaults(self, version=None, values=None):
        if version is None:
            version = versioned_saved_model.CURRENT_VERSION
        return versioned_saved_model.collect_attribute_defaults(self, version, values)

    def update_attribute_set(self, kw=None, *, version=None):
        self.do_update_attribute_set(self.get_attribute_defaults(version, kw))

    def do_update_attribute_set(self, d):
        for k in d:
            if not hasattr(self, k):
                try:
                    setattr(self, k, d[k])
                except AttributeError:
                    print("Attribute Error", self, k, d[k])

    def attribute(self, *args, **kwargs):
        if 'showall' in kwargs:
            return {x: self.attribute(x) for x in self.get_attribute_defaults()}

        if len(args) == 0:
            return list(self.get_attribute_defaults())
        elif len(args) == 1:
            if hasattr(self, args[0]):
                return getattr(self, args[0])
        elif len(args) == 2:
            if hasattr(self, args[0]):
                setattr(self, args[0], args[1])
        else:
            pass

    def get_editor_menus(self):
        '''
        show custom menu in editor panel
        '''
        return []

    def __setstate__(self, state):
        super(Model, self).__setstate__(state)
        self.do_update_attribute_set(self.attribute_set({}))

    def retired_attributes(self):
        version = self.root().saved_data_version
        historical = versioned_saved_model.collect_historical_defaults(self, version)
        if not historical:
            return set()
        return historical.keys() - self.get_attribute_defaults(version).keys()

    def translate_attribute_set(self, source_version):
        """
        Apply registered target-version steps to this node.
        """
        findings = []
        reset = set()
        for target, outputs, translate in self.get_compatibility_steps():
            if not source_version < target <= versioned_saved_model.CURRENT_VERSION:
                continue
            if reset.intersection(outputs):
                continue
            try:
                values = translate(self)
            except Exception as error:
                defaults = self.get_attribute_defaults()
                values = {name: defaults[name] for name in outputs}
                reset.update(outputs)
                outcome = 'fallback'
                message = f'{error}. Reset {", ".join(outputs)} to current defaults.'
            else:
                if values is None:
                    continue
                if set(values) != set(outputs):
                    raise ValueError(f'{translate.__qualname__} returned fields other than its declared outputs.')
                outcome = 'translated'
                message = f'Updated {", ".join(outputs)} to settings version {target}.'
            for name, value in values.items():
                setattr(self, name, value)
            findings.append({
                'path': self.fullpath() or 'root',
                'rule': translate.__qualname__,
                'target_version': target,
                'fields': tuple(outputs),
                'outcome': outcome,
                'message': message,
            })
        return findings

    def is_enabled(self):
        '''
        check if all parents are all enabled
        '''
        p = self
        while p is not None:
            if not p.enabled:
                return False
            p = p._parent
        return True

    def gather_enebled_flags(self, parent):
        enabled = {}
        for o in parent.walk():
            fname = o.fullname()
            enabled[fname] = o.enabled
        return enabled

    def apply_enebled_flags(self, parent, enabled):
        for o in parent.walk():
            fname = o.fullname()
            if fname in enabled:
                o.enabled = enabled[fname]

    @property
    def parent(self):
        return self._parent

    @property
    def parents(self):
        parents = []
        p = self
        while True:
            p = p._parent
            if p is None:
                break
            parents.insert(0, p)
        return parents

    def verify_setting(self):
        '''
        a check routine to seting verificaiton comes here.
        return flag,  text, long explanation
        '''
        return True, '', ''

    def verify_setting2(self, engine):
        """
        Check settings that need the current engine or mesh.
        """
        return True, '', ''

    def GetItemText(self, indices):
        key = ''
        d0 = self
        for k in indices:
            key = list(d0.keys())[k]
            d0 = d0[key]
        return key

    def GetChildrenCount(self, indices):
        d0 = self
        for k in indices:
            key = list(d0.keys())[k]
            d0 = d0[key]
        return len(d0)

    def GetItem(self, indices):
        d0 = self
        for k in indices:
            key = list(d0)[k]
            d0 = d0[key]
        return d0

    def GetIndices(self):
        parents = self.parents+[self, ]
        indices = [list(parents[i]).index(parents[i+1].name())
                   for i in range(len(parents)-1)]
        return indices

    def get_child(self, id):
        return self[list(self.keys())[id]]

    def get_children(self):
        return list(self.values())

    def get_possible_child(self):
        return []

    def get_possible_child_menu(self):
        return [('', cls) for cls in self.get_possible_child()]

    def get_special_menu(self, evt):
        return []

    def add_item(self, txt, cls,  **kwargs):
        after = kwargs.pop("after", None)
        before = kwargs.pop("before", None)

        if cls.unique_child:
            if txt in self:
                assert False, "this class (unique_child) already exists"
            obj = cls(**kwargs)
            self[txt] = obj
            return txt

        m = []
        for k in self.keys():
            ll = len(k)
            while ll >= 0:
                if k[ll-1].isdigit():
                    ll = ll-1
                else:
                    break

            name = k[:ll]
            if name == txt:
                if len(k) > len(name):
                    m.append(int(k[ll:]))

        if len(m) == 0:
            name = txt+str(1)
        else:
            name = txt + str(max(m)+1)

        obj = cls(**kwargs)
        done = False
        if obj.mustbe_firstchild:
            old_contents = self._contents
            self._contents = OrderedDict()
            self[name] = obj
            names = list(old_contents)
            for n in names:
                self[n] = old_contents[n]
            done = True
        elif after is not None:
            old_contents = self._contents
            self._contents = OrderedDict()
            names = list(old_contents)
            for n in names:
                self[n] = old_contents[n]
                if n == after.name():
                    self[name] = obj
                    done = True
                    # break
        elif before is not None:
            old_contents = self._contents
            self._contents = OrderedDict()
            names = list(old_contents)
            for n in names:
                if n == before.name():
                    self[name] = obj
                    done = True
                self[n] = old_contents[n]
                # if done: break

        if not done:
            self[name] = obj
        return name

    def postprocess_after_add(self, engine):
        pass

    def add_itemobj(self, txt, obj, nosuffix=False):

        m = []
        for k in self.keys():
            if k.startswith(txt):
                for x in k[len(txt):]:
                    if not x.isdigit():
                        break
                else:
                    m.append(int(k[len(txt):]))
        if len(m) == 0:
            if nosuffix:
                name = txt
            else:
                name = txt+str(1)
        else:
            name = txt + str(max(m)+1)
        self[name] = obj
        return name

    def panel2_tabname(self):
        return "Selection"

    def panel3_tabname(self):
        return "Init."

    def panel4_tabname(self):
        return "Contrib."

    def panel1_param(self):
        return []

    def panel2_param(self):
        return []

    def panel2_sel_labels(self):
        return ['selection']

    def panel2_all_sel_index(self):
        try:
            idx = [int(x) for x in self.sel_index]
        except:
            idx = []
        return [idx]

    def is_wildcard_in_sel(self):
        ans = [False, ]
        try:
            idx = [int(x) for x in self.sel_index]
        except:
            ans[0] = True
        return ans

    def panel3_param(self):
        return []

    def panel4_param(self):
        return []

    def panel1_tip(self):
        return None

    def panel2_tip(self):
        return None

    def panel3_tip(self):
        return None

    def panel4_tip(self):
        return None

    def get_panel1_value(self):
        return []

    def get_panel2_value(self):
        return (self.sel_index_txt,)

    def get_panel3_value(self):
        return []

    def get_panel4_value(self):
        return []

    def import_panel1_value(self, v):
        '''
        return value : gui_update_request
        '''
        return False

    def import_panel2_value(self, v):
        '''
        return value : gui_update_request
        '''
        if not self.sel_readonly:
            self.sel_index_txt = str(v[0])
            try:
                arr = convert_sel_txt(str(v[0]), self._global_ns)
                self.sel_index = arr
            except:
                pass
        return False

    def import_panel3_value(self, v):
        '''
        return value : gui_update_request
        '''
        return False

    def import_panel4_value(self, v):
        '''
        return value : gui_update_request
        '''
        return False

    def onItemSelChanged(self, evt):
        '''
        GUI response when model object is selected in
        the dlg_edit_model
        '''
        viewer = evt.GetEventObject().GetTopLevelParent().GetParent()
        viewer.set_view_mode('',  self)

    def export_modeldata(self):
        pass

    def write_setting(self, fid):
        pass

    def preprocess_params(self, engine):
        pass

    def walk(self):
        yield self
        for k in self.keys():
            for x in self[k].walk():
                yield x

    def walk_enabled(self, skip_self=False):
        '''
        skip_self: not return the top level model
        '''
        if not self.is_enabled():
            return
        if not skip_self:
            yield self
        for k in self.keys():
            if not self[k].is_enabled():
                continue
            for x in self[k].walk_enabled():
                yield x

    def iter_enabled(self):
        for child in self.values():
            if not child.enabled:
                continue
            yield child
    enum_enabled = iter_enabled  # backward compabibility.

    def name(self):
        if self._parent is None:
            return 'root'
        for k in self._parent.keys():
            if self._parent[k] is self:
                return k
        return "No Parent"

    def rename(self, new_name):
        if self.name() == 'root':
            assert False, "can't rename root"

        new_cnt = []
        for key in self._parent.keys():
            if self._parent[key] is self:
                new_cnt.append((new_name, self._parent[key]))
            else:
                new_cnt.append((key, self._parent[key]))

        parent = self._parent
        for key in list(self._parent):
            parent[key]._parent = None
            del parent[key]

        for key, value in new_cnt:
            parent[key] = value

    def get_probes(self):
        '''
        return probe name
        '''
        return []

    @property
    def derived_variables(self):
        return []

    @property
    def probe_variables(self):
        if hasattr(self, "get_probes"):
            return self.get_probes()
        return []

    def nicetxt_derived_variables(self, l=50):
        from textwrap import wrap

        splitted = wrap('. '.join(self.derived_variables), l,
                        fix_sentence_endings=True)
        tmp = [','.join(x.split('.')) for x in splitted]
        txt = "\n".join(tmp)

        if len(txt) == 0:
            return "(none)"
        return txt

    def nicetxt_probe_variables(self, l=50):
        from textwrap import wrap

        splitted = wrap('. '.join(self.probe_variables), l,
                        fix_sentence_endings=True)
        tmp = [','.join(x.split('.')) for x in splitted]
        txt = "\n".join(tmp)

        if len(txt) == 0:
            return "(none)"
        return txt

    def split_digits(self):
        '''
        split tailing digits
        '''
        name = self.name()
        l = -1
        if not name[l].isdigit():
            return name, '0'

        while name[l].isdigit():
            l = l-1
        l = l+1
        return name[:l], name[l:]

    def insert_item(self, index, name, item):
        items = list(self._contents.items())
        items.insert(index, (name, item))
        self._contents = OrderedDict(items)
        item.set_parent(self)

    def set_parent(self, parent):
        self._parent = parent

    def on_created_in_tree(self):
        # called when item is newly created in Tree from GUI
        None

    def fullname(self):
        '''
        returns 'root.Phys.Boundary...'
        '''
        olist = [self]
        o = self
        while o._parent is not None:
            o = o._parent
            olist.append(o)
        names = [o.name() for o in olist]
        return '.'.join(reversed(names))

    def fullpath(self):
        '''
        returns 'Phys.Boundary...'
        similar to fullname but without "root"
        can be used to root[obj.fullpath()] to get model object
        '''
        olist = [self]
        o = self
        while o._parent is not None:
            o = o._parent
            olist.append(o)
        names = [o.name() for o in olist]
        return '.'.join(reversed(names[:-1]))

    def root(self):
        o = self
        while o._parent is not None:
            o = o._parent
        return o

    def has_ns(self):
        return isinstance(self, NS_mixin)

    def has_nsref(self):
        return isinstance(self, NSRef_mixin)

    def add_node(self, name='', cls='', version=None):
        """
        Construct an exported node, using version 0 for old two-argument calls.
        """
        if version is None:
            version = 0
            root = self.root()
            if not root._schema_version_established:
                root._schema_version_established = True
                root.saved_data_version = 0

        if version > versioned_saved_model.CURRENT_VERSION:
            raise ValueError(f"Unsupported saved settings version {version!r}")

        if name not in self:
            self[name] = versioned_saved_model.construct_saved_node(cls, version)
        return self[name]

    def set_script_idx(self, idx=1):
        self._script_name = 'obj'+str(idx)

        for name in self.keys():
            node = self[name]
            idx = idx + 1
            idx = node.set_script_idx(idx=idx)
        return idx

    def save_attribute_set(self, skip_def_check):
        ans = []
        version = self.root().saved_data_version
        defvalue = self.get_attribute_defaults(version)
        retired = self.retired_attributes()
        # A module can keep saving selected historical fields during migration.
        historical = versioned_saved_model.collect_historical_defaults(self, version)
        fields = dict.fromkeys([*defvalue, *historical])

        for attr in fields:
            if attr.startswith("_") or attr in retired or attr == 'saved_data_version':
                continue
            if hasattr(self, attr+"_txt"):
                # if _txt exists, _txt is the GUI interface text
                # and the internal value must be evaluated from text.
                continue

            value = self.attribute(attr)
            if attr not in defvalue:
                if hasattr(self, attr):
                    ans.append(attr)
                continue
            mycheck = True

            try:
                # print attr, type(value), value, type(defvalue[attr]), defvalue[attr]
                if type(value) != type(defvalue[attr]):
                    mycheck = True
                else:  # for numpy array
                    if (hasattr(value, "shape") and
                        hasattr(defvalue[attr], "shape") and
                            value.shape != defvalue[attr].shape):
                        mycheck = True
                    else:
                        mycheck = value != defvalue[attr]  # for numpy array
                    if isinstance(mycheck, np.ndarray):
                        mycheck = mycheck.any()
                    else:
                        mycheck = any(mycheck)
            except TypeError:
                try:
                    mycheck = value != defvalue[attr]
                except:
                    pass
            if mycheck or skip_def_check:
                ans.append(attr)
        return ans

    #
    #  Scirpt generation routines. generate_script calls several helper routines
    #
    def _export_attributes(self, skip_def_check, relocatable):
        attrs = self.save_attribute_set(skip_def_check)
        if relocatable:
            root = self.root()
            if self is root:
                attrs = [attr for attr in attrs if attr not in ('model_path', 'root_path')]
            elif self is root['General']:
                attrs = [attr for attr in attrs if attr != 'model_source']
        return attrs

    def relocatable_export_inputs(self, directory, input_paths=None):
        """
        Resolve declared external inputs from the proposed export location.
        """
        inputs = []
        errors = []
        input_paths = {} if input_paths is None else input_paths
        for node in self.walk():
            attr = node.relocatable_input_attribute
            if attr is None:
                continue
            path = input_paths.get(id(node), getattr(node, attr))
            if not path:
                continue
            is_directory = node.relocatable_input_is_directory
            prefix = '{source}/'
            if is_directory and path == '{source}':
                relative = '.'
            elif path.startswith(prefix):
                relative = path[len(prefix):]
            else:
                relative = None
            if (relative is None or os.path.isabs(relative) or
                    any(token in relative for token in ('$', '{'))):
                errors.append(f'{node.fullpath()}: use a {{source}}-relative input path: {path}')
                continue
            target = os.path.abspath(os.path.join(directory, relative))
            exists = os.path.isdir if is_directory else os.path.isfile
            if not exists(target):
                errors.append(f'{node.fullpath()}: input is missing relative to the export: {path}')
            else:
                inputs.append(target)
        if errors:
            raise ValueError('\n'.join(errors))
        return inputs

    def _export_attribute_value(self, attr, input_paths):
        if input_paths and attr == self.relocatable_input_attribute and id(self) in input_paths:
            return input_paths[id(self)]
        return self.attribute(attr)

    def _generate_script_json(self, skip_def_check=False, dir=None,
                             filename='model.json', relocatable=False,
                             input_paths=None):
        """
        Write this model tree as a JSON model description. JSON file is loaded
        using load_model_json.
        """
        if dir is None:
            dir = os.getcwd()

        def node_to_dict(node, name):
            attributes = OrderedDict()
            for attr in sorted(node._export_attributes(skip_def_check, relocatable)):
                attributes[attr] = repr(node._export_attribute_value(attr, input_paths))

            # The script exporter writes namespace names independently of the
            # normal attribute selection, so keep that behavior here too.
            if ((node.has_ns() or node.has_nsref()) and
                    node.get_ns_name() is not None):
                attributes['ns_name'] = repr(node.ns_name)

            children = []
            ns_names = []
            for child_name in node.keys():
                child = node[child_name]
                children.append(node_to_dict(child, child_name))
                if child.has_ns():
                    if child.get_ns_name() is None:
                        continue
                    if child.ns_name not in ns_names:
                        ns_names.append(child.ns_name)
                        child.write_ns_script_data(dir=dir)

            result = OrderedDict((
                ('name', name),
                ('class', node.__class__.__module__ + '.' +
                 node.__class__.__name__),
            ))
            if attributes:
                result['attributes'] = attributes
            if children:
                result['children'] = children
            return result

        model_dict = OrderedDict((
            ('format_version', 1),
            ('saved_data_version', self.root().saved_data_version),
            ('model', node_to_dict(self, 'Root')),
        ))
        if relocatable:
            model_dict['relocatable'] = True
        with open(os.path.join(dir, filename), 'w') as fid:
            json.dump(model_dict, fid, indent=2)
        return model_dict

    def _generate_model_script(self, script=None,
                               skip_def_check=False,
                               dir=None, relocatable=False, input_paths=None):
        # assigne script index if root node
        if script is None:
            self.set_script_idx()
            script = []
            version = self.root().saved_data_version
            script.append(f'saved_data_version = {version}')
            script.append('obj1 = MFEM_ModelRoot(use_saved_version=saved_data_version)')

        attrs = self._export_attributes(skip_def_check, relocatable)
        for attr in attrs:
            value = self._export_attribute_value(attr, input_paths)
            script.append(self._script_name + '.'+attr + ' = ' +
                          value.__repr__())

        if (self.has_ns() or self.has_nsref()) and self.get_ns_name() is not None:
            script.append(self._script_name + '.ns_name = "' +
                          self.ns_name + '"')

        ns_names = []
        for name in self.keys():
            node = self[name]

            script.append(node._script_name +
                          ' = ' + self._script_name +
                          '.add_node(name = "'+name + '"' +
                          ', cls = '+node.__class__.__name__ + ', version=saved_data_version)')
            script = node._generate_model_script(script=script,
                                                 skip_def_check=skip_def_check,
                                                 dir=dir, relocatable=relocatable,
                                                 input_paths=input_paths)
            if node.has_ns():
                if node.get_ns_name() is None:
                    continue
                if not node.ns_name in ns_names:
                    ns_names.append(node.ns_name)
                    node.write_ns_script_data(dir=dir)

        return script

    def _generate_main_script(self, relocatable=False):

        script = []
        script.append('import time, datetime')
        script.append('stime = time.time()')
        script.append('')
        script.append('if mfem_config.use_parallel:')
        script.append('    from petram.engine import ParallelEngine as Eng')
        script.append('else:')
        script.append('    from petram.engine import SerialEngine as Eng')
        script.append('')
        script.append('import petram.debug as debug')
        script.append('debug.set_debug_level(debug_level)')
        script.append('')
        script.append('model = make_model()')
        if relocatable:
            script.append('model.root_path = os.getcwd()')
            script.append('model.model_path = os.getcwd()')
        script.append('')
        script.append('eng = Eng(model = model)')
        script.append('eng.show_environment()')
        script.append('')

        script.append('solvers = eng.run_build_ns()')
        # script.append('solvers = eng.preprocess_modeldata()')
        # script.append('if myid == 0: model.save_to_file("model_proc.pmfm", meshfile_relativepath = False)')
        script.append('')
        script.append('is_first = True')
        script.append('for s in solvers:')
        script.append('    s.run(eng, is_first=is_first)')
        script.append('    is_first=False')
        script.append('')
        script.append('eng.show_variables()')
        script.append('if myid == 0:')
        script.append('    print("End Time " + ')
        script.append(
            '          datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f"))')
        script.append(
            '    print("Total Elapsed Time: " + str(time.time()-stime) + "s")')
        script.append('    print("Petra-M Normal End")')

        return script

    def _generate_import_section(self, script):
        from petram.helper.variables import var_g
        from collections import OrderedDict

        d1 = OrderedDict()
        d2 = OrderedDict()
        for x in var_g.keys():
            err = False
            try:
                d1[x] = var_g[x].__module__
            except:
                try:
                    d1[x] = var_g[x].__class__.__module__
                except:
                    assert False, "can not generate script for " + x

        for x in self.walk():
            d2[x.__class__.__name__] = x.__class__.__module__

        for key in d1.keys():
            if d1[key] == '__builtin__':
                continue  # skip something like pi....(PY2)
            if d1[key] == 'builtins':
                continue  # skip something like pi....(PY3)
            script.append('from '+d1[key] + ' import ' + key)
        script.append('')
        for key in d2.keys():
            script.append('from '+d2[key] + ' import ' + key)

        script.append('from collections import OrderedDict')

    def generate_script(self, skip_def_check=False, dir=None, nofile=False,
                        parallel=False, filename='model.py',
                        petram_array_id=0, petram_array_len=1, *, relocatable=False,
                        input_paths=None):
        """
        generate script create model.py and model.json

        two files contains essentially the same infomation to conctruct model.
        model.py is used as a python script to run a simulaiton.
        modeo.json is use as a record of model.

        """
        if dir is None:
            dir = os.getcwd()
        if relocatable:
            self.relocatable_export_inputs(dir, input_paths)
        elif input_paths:
            raise ValueError('Input path mappings require a relocatable export')

        script = []
        script.extend(['import os',
                       'import os',
                       '',
                       'if __name__=="__main__":',
                       '    from mfem.common.arg_parser import ArgParser',
                       '    parser = ArgParser(description="PetraM sciprt")',
                       '    parser.add_argument("-s", "--force-serial", ',
                       '                     action = "store_true", ',
                       '                     default = True,',
                       '                     help="Use serial model even if nproc > 1.")',
                       '    parser.add_argument("-p", "--force-parallel", ',
                       '                     action = "store_true", ',
                       '                     default = False,',
                       '                     help="Use parallel model even if nproc = 1.")',
                       '    parser.add_argument("-d", "--debug-param", ',
                       '                     action = "store", ',
                       '                     default = 1, type=int) ',
                       '',
                       '    args = parser.parse_args()',
                       '    if args.force_parallel:',
                       '        use_parallel = True',
                       '        args.force_serial = False',
                       '    else:',
                       '        use_parallel = False',
                       '',
                       '    import  petram.mfem_config as mfem_config',
                       '    mfem_config.use_parallel = use_parallel',
                       '    debug_level=args.debug_param',
                       '',
                       '    os.environ["PETRAM_ARRAY_ID"] = "' +
                       str(petram_array_id)+'"',
                       '    os.environ["PETRAM_ARRAY_COUNT"] = "' +
                       str(petram_array_len)+'"',
                       '',
                       '# this is needed if this file is being imported',
                       'if not "use_parallel" in locals():',
                       '    use_parallel = False',
                       '#set default parallel/serial flag',
                       'if use_parallel:',
                       '    from mpi4py import MPI',
                       '    num_proc = MPI.COMM_WORLD.size',
                       '    myid = MPI.COMM_WORLD.rank',
                       'else:',
                       '    myid = 0',
                       '    num_proc = 1', ])

        script.append('')
        self._generate_import_section(script)
        script.append('')

        script2 = self._generate_model_script(
            skip_def_check=skip_def_check,
            dir=dir, relocatable=relocatable, input_paths=input_paths)

        script.append('def make_model():')
        for x in script2:
            script.append(' '*4 + x)
        if relocatable:
            script.append('    source_dir = os.path.dirname(os.path.realpath(__file__))')
            script.append("    obj1['General'].model_source = source_dir")
        script.append(' '*4 + 'return obj1')

        script.append('')
        script.extend(['if __name__ == "__main__":',
                       '    if (myid == 0): parser.print_options(args)'
                       '', ])

        script.append('')
        main_script = self._generate_main_script(relocatable=relocatable)
        for x in main_script:
            script.append(' '*4 + x)

        path1 = os.path.join(dir, filename)
        fid = open(path1, 'w')
        fid.write('\n'.join(script))
        fid.close()

        self._generate_script_json(skip_def_check=skip_def_check, dir=dir,
                                   relocatable=relocatable, input_paths=input_paths)

        return script


    def load_gui_figure_data(self, viewer):
        '''
        called when mfem_viewer opened to set inital figure (geometry)
        plottting data.

        return value : (view_mode, name, data)
        '''
        return None, None, None

    def is_viewmode_grouphead(self):
        return False

    def update_figure_data(self, *args, **kwargs):
        del args
        del kwargs

    def figure_data_name(self):
        return self.name()

    def update_after_ELChanged2(self, evt):
        '''
        return True if edit panel needs update
        '''
        return False

    def update_after_ELChanged(self, dlg):
        '''
        return True if edit panel needs update
        '''
        return False

    def use_essential_elimination(self):
        return True

    def no_t2_elimination(self):
        # suppress col elimination t2 defined by the extra variable
        return False

    def no_t1_elimination(self):
        # suppress col elimination t2 defined by the extra variable
        return False

    def no_colreset(self):
        # suppress col reset, during the ess. elimination
        return False

    def no_rowreset(self):
        # suppress row reset, during the ess. elimination
        return False

class Bdry(Model):
    can_delete = True
    is_essential = False

    def attribute_set(self, v):
        v = super(Bdry, self).attribute_set(v)
        v['sel_readonly'] = True
        v['esse_elim_txt'] = True

        return v

    def get_possible_child(self):
        return self.parent.get_possible_bdry()

    def panel2_param(self):
        return [["Boundary",  'remaining',  0, {'changing_event': True,
                                                'setfocus_event': True,
                                                'validator': validate_sel2,
                                                'validator_param': self}]]

    def use_essential_elimination(self):
        return self.esse_elim_txt


class Pair(Model):
    can_delete = True
    is_essential = False

    def attribute_set(self, v):
        v = super(Pair, self).attribute_set(v)
        v['sel_readonly'] = False
        v['src_index'] = []
        v['sel_index'] = []
        v['src_index_txt'] = ''
        v['sel_index_txt'] = ''

        return v

    def get_possible_child(self):
        return self.parent.get_possible_pair()

    def panel2_param(self):
        return [["Source",  '',  0, {'changing_event': True,
                                     'setfocus_event': True,
                                     'validator': validate_sel,
                                     'validator_param': self}],
                ["Destination",  '',  0, {'changing_event': True,
                                          'setfocus_event': True,
                                          'validator': validate_sel,
                                          'validator_param': self}], ]

    def panel2_sel_labels(self):
        return ['source', 'destination']

    def panel2_all_sel_index(self):
        try:
            idx = [int(x) for x in self.sel_index]
        except:
            idx = []
        try:
            idx2 = [int(x) for x in self.src_index]
        except:
            idx2 = []

        return [idx2, idx]

    def is_wildcard_in_sel(self):
        ans = [False, False]
        try:
            idx = [int(x) for x in self.src_index]
        except:
            ans[0] = True
        try:
            idx2 = [int(x) for x in self.sel_index]
        except:
            ans[1] = True
        return ans

    def get_panel2_value(self):
        return (self.src_index_txt, self.sel_index_txt)

    def import_panel2_value(self, v):

        self.src_index_txt = str(v[0])
        self.sel_index_txt = str(v[1])

        try:
            arr = convert_sel_txt(str(v[0]), self._global_ns)
            self.src_index = arr
        except:
            pass
        try:
            arr = convert_sel_txt(str(v[1]), self._global_ns)
            self.sel_index = arr
        except:
            pass
        return False

    def process_sel_index(self, choice=None, internal_bdr=None):
        # interanl_bdr is ignored..
        try:
            arr = convert_sel_txt(self.src_index_txt, self._global_ns)
            self.src_index = arr
        except:
            assert False, "failed to convert "+self.src_index_txt

        try:
            arr = convert_sel_txt(self.sel_index_txt, self._global_ns)
            self.sel_index = arr
        except:
            assert False, "failed to convert "+self.sel_index_txt

        if len(self.sel_index) == 0:
            self._sel_index = []
        elif self.sel_index[0] == '':
            self._sel_index = []
        else:
            self._sel_index = [int(i) for i in self.sel_index]
        if len(self.src_index) == 0:
            self._src_index = []
        elif self.src_index[0] == '':
            self._src_index = []
        else:
            self._src_index = [int(i) for i in self.src_index]
        self._sel_index = self._sel_index + self._src_index

        if choice is not None:
            ret = np.array(self._sel_index)
            ret = list(ret[np.isin(ret, choice)])
            self._sel_index = ret
            ret = np.array(self._src_index)
            ret = list(ret[np.isin(ret, choice)])
            self._src_index = ret

        return self._sel_index


class Domain(Model):
    can_delete = True
    is_essential = False

    def attribute_set(self, v):
        v = super(Domain, self).attribute_set(v)
        v['sel_readonly'] = True
        return v

    def get_possible_child(self):
        return self.parent.get_possible_domain()

    def panel2_param(self):
        return [["Domain",  'remaining',  0, {'changing_event': True,
                                              'setfocus_event': True,
                                              'validator': validate_sel,
                                              'validator_param': self}], ]


class Edge(Model):
    can_delete = True
    is_essential = False

    def attribute_set(self, v):
        v = super(Edge, self).attribute_set(v)
        v['sel_readonly'] = True
        return v

    def get_possible_child(self):
        return self.parent.get_possible_edge()

    def panel2_param(self):
        return [["Edge",  'remaining',  0, {'changing_event': True,
                                            'setfocus_event': True,
                                            'validator': validate_sel,
                                            'validator_param': self}], ]


class Point(Model):
    can_delete = True
    is_essential = False

    def attribute_set(self, v):
        v = super(Point, self).attribute_set(v)
        v['sel_readonly'] = True
        return v

    def get_possible_child(self):
        return self.parent.get_possible_point()

    def panel2_param(self):
        return [["Point",  'remaining',  0, {'changing_event': True,
                                             'setfocus_event': True,
                                             'validator': validate_sel,
                                             'validator_param': self}], ]


def load_model_script(path):
    """
    Import a Python model script and return its make_model() result.
    """
    path = os.path.realpath(path)
    spec = importlib.util.spec_from_file_location("petram.user_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.make_model()
    if not model._schema_version_established:
        model.saved_data_version = 0
    model._compatibility_findings = versioned_saved_model.apply_model_compatibility(model)
    return model


def load_model_json(path):
    """
    Restore a model tree and its saved settings from trusted JSON.
    """
    filename = path

    def fail(where, message):
        raise ValueError("{}: {}: {}".format(filename, where, message))

    try:
        with open(filename, 'r') as fid:
            document = json.load(fid)
    except Exception as exc:
        raise ValueError("{}: failed to read JSON: {}".format(filename, exc)) from exc

    if not isinstance(document, dict):
        fail('document', 'expected an object')
        
    unknown = set(document) - {'format_version', 'saved_data_version', 'model', 'relocatable'}
    if unknown:
        fail('document', 'unknown fields: {}'.format(', '.join(sorted(unknown))))
    if type(document.get('format_version')) is not int or \
            document['format_version'] != 1:
        fail('format_version', 'unsupported format version {!r}'.format(
            document.get('format_version')))
    if 'model' not in document or not isinstance(document['model'], dict):
        fail('model', 'expected a model object')
    relocatable = document.get('relocatable', False)
    if type(relocatable) is not bool:
        fail('relocatable', 'expected a Boolean')

    source_version = document.get('saved_data_version', 0)
    if source_version > versioned_saved_model.CURRENT_VERSION:
        fail('saved_data_version', f'unsupported saved settings version {source_version!r}')

    # Keep this import lazy: the selected MFEM backend depends on the caller's
    # execution mode, which must be configured before values are restored.
    from petram.helper.variables import var_g
    value_namespace = dict(var_g)
    value_namespace['OrderedDict'] = OrderedDict

    def resolve_class(class_path, node_path):
        if not isinstance(class_path, str) or '.' not in class_path:
            fail(node_path, "invalid class path {!r}".format(class_path))
        module_name, class_name = class_path.rsplit('.', 1)
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, class_name)
        except Exception as exc:
            raise ValueError("{}: {}: failed to import class {}: {}".format(
                filename, node_path, class_path, exc)) from exc
        if not isinstance(cls, type) or not issubclass(cls, Model):
            fail(node_path, "class path {!r} does not identify a Model subclass".format(
                class_path))
        return cls

    def validate_node(data, node_path):
        if not isinstance(data, dict):
            fail(node_path, 'expected a node object')
        unknown = set(data) - {'name', 'class', 'attributes', 'children'}
        if unknown:
            fail(node_path, 'unknown fields: {}'.format(', '.join(sorted(unknown))))
        for field in ('name', 'class'):
            if field not in data:
                fail(node_path, "missing {!r}".format(field))
        if not isinstance(data['name'], str):
            fail(node_path, "'name' must be a string")
        if not isinstance(data.get('attributes', {}), dict):
            fail(node_path, "'attributes' must be an object")
        if not isinstance(data.get('children', []), list):
            fail(node_path, "'children' must be a list")
        child_names = set()
        for child in data.get('children', []):
            if not isinstance(child, dict) or not isinstance(child.get('name'), str):
                fail(node_path, "each child must be an object with a string name")
            if child['name'] in child_names:
                fail(node_path, "duplicate child name {!r}".format(child['name']))
            child_names.add(child['name'])
        for attr, expression in data.get('attributes', {}).items():
            if not isinstance(attr, str) or not isinstance(expression, str):
                fail(node_path, "attribute names and values must be strings")
        return data

    def restore_node(data, node, node_path):
        attributes = data.get('attributes', {})
        node._saved_attributes = frozenset(attributes)
        for attr, expression in attributes.items():
            try:
                value = eval(expression, value_namespace)
                setattr(node, attr, value)
            except Exception as exc:
                raise ValueError(
                    "{}: {} attribute {!r}: failed to restore {!r}: {}".format(
                        filename, node_path, attr, expression, exc)) from exc

        for child_data in data.get('children', []):
            child_name = child_data['name']
            child_path = node_path + '/' + child_name
            validate_node(child_data, child_path)
            child_class = resolve_class(child_data['class'], child_path)
            try:
                child = node.add_node(name=child_name, cls=child_class, version=source_version)
            except Exception as exc:
                raise ValueError("{}: {}: failed to construct child: {}".format(
                    filename, child_path, exc)) from exc
            if not isinstance(child, child_class):
                fail(child_path, 'existing constructor child has class {}, expected {}'.format(
                    child.__class__.__module__ + '.' + child.__class__.__name__,
                    child_class.__module__ + '.' + child_class.__name__))
            restore_node(child_data, child, child_path)

    root_data = validate_node(document['model'], 'model')
    root_class = resolve_class(root_data['class'], 'model')
    try:
        model = root_class()
    except Exception as exc:
        raise ValueError("{}: model: failed to construct root class {}: {}".format(
            filename, root_data['class'], exc)) from exc
    restore_node(root_data, model, root_data['name'])
    model.saved_data_version = source_version
    model._compatibility_findings = versioned_saved_model.apply_model_compatibility(model)
    if relocatable:
        model['General'].model_source = os.path.dirname(os.path.realpath(path))
    return model
