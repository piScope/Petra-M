"""
Utility for handling versioned saved Petra-M models.

CURRENT_VERSION is the supported settings schema. Each model saves one source version.
On the linked tree, run inherited steps in target order above the saved version.
A failed step resets only its declared outputs to fresh current defaults.
This design requires defaults from attribute_set() stay fixed. Introduce a new field to change one.
Versioned defaults restore historical fields and determine which fields retire.
"""
from contextvars import ContextVar

from petram.debug import init_dprints


CURRENT_VERSION = 1
dprint1 = init_dprints('VERSIONED_SAVED_MODEL')[0]
_saved_construction = ContextVar('saved_model_construction', default=None)


def construct_saved_node(cls, version):
    """
    Make the source version available to one matching Base initialization.
    """
    token = _saved_construction.set((cls, version))
    try:
        if cls.accepts_attribute_version:
            return cls(attribute_version=version)
        return cls()
    finally:
        _saved_construction.reset(token)


def take_construction_version(node):
    """
    Consume the source version before the subclass creates any children.
    """
    pending = _saved_construction.get()
    if pending is not None and type(node) is pending[0]:
        _saved_construction.set(None)
        return pending[1]
    return None


def _attribute_snapshots(owner):
    prefix = 'attribute_set_'
    return {
        int(name[len(prefix):]): method
        for name, method in vars(owner).items()
        if name.startswith(prefix) and name[len(prefix):].isdecimal()
    }


def collect_attribute_defaults(node, version, values=None):
    """
    Combine ordinary defaults with the latest class-local snapshot per MRO level.
    """
    defaults = node.attribute_set({} if values is None else dict(values))
    for owner in reversed(type(node).__mro__):
        snapshots = _attribute_snapshots(owner)
        selected = max((number for number in snapshots if number <= version), default=None)
        if selected is not None:
            defaults.update(snapshots[selected](node, {}))
    return defaults


def collect_historical_defaults(node, version):
    """
    Collect the most recent defaults for fields declared before the given version.
    """
    versions = {
        number
        for owner in type(node).__mro__
        for number in _attribute_snapshots(owner)
        if number < version
    }
    defaults = {}
    for number in sorted(versions):
        defaults.update(collect_attribute_defaults(node, number))
    return defaults


def apply_model_compatibility(model, source_version=None):
    """
    Translate a linked model or subtree and return its structured findings.
    """
    whole_model = source_version is None
    if whole_model:
        source_version = model.saved_data_version
    findings = []
    for node in model.walk():
        node.update_attribute_set(version=source_version)
        if source_version < CURRENT_VERSION:
            node.update_attribute_set()
            findings.extend(node.translate_attribute_set(source_version))
    if whole_model:
        model.saved_data_version = CURRENT_VERSION
        model._schema_version_established = True
    return findings


def report_model_compatibility(model, *, dialog_parent=None):
    """
    Run compatibility and deliver pending findings to the first consumer.
    """
    findings = [*model._compatibility_findings, *apply_model_compatibility(model)]
    model._compatibility_findings = ()
    if not findings:
        return
    if dialog_parent is None:
        dprint1(format_compatibility_findings(findings), notrim=True)
    else:
        from petram.pi.messages import show_compatibility_findings

        show_compatibility_findings(dialog_parent, findings)


def format_compatibility_findings(findings):
    return '\n'.join(f"{item['path']} ({item['rule']}) {item['message']}"
                     for item in findings)


