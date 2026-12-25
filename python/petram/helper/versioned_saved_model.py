"""
Utility for handling versioned saved Petra-M models.

CURRENT_VERSION is the supported settings schema. Each model saves one source version.
On the linked tree, run inherited steps in target order above the saved version.
A failed step resets only its declared outputs to fresh current defaults.
This design requires defaults from attribute_set() stay fixed. Introduce a new field to change one.
retired_attributes() omits retired fields from saves. Legacy defaults support translation.
"""
from petram.debug import init_dprints


CURRENT_VERSION = 1
dprint1 = init_dprints('VERSIONED_SAVED_MODEL')[0]


def apply_model_compatibility(model, source_version=None):
    """
    Translate a linked model or subtree and return its structured findings.
    """
    whole_model = source_version is None
    if whole_model:
        source_version = model.saved_data_version
    findings = []
    if source_version < CURRENT_VERSION:
        for node in model.walk():
            node.restore_legacy_attributes(source_version)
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


