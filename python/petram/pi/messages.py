"""
Dialog messages shared by Petra-M GUI components.
"""

def show_compatibility_findings(parent, findings):
    """
    Display the findings from a model or subtree compatibility pass.
    """
    from petram.helper.versioned_saved_model import format_compatibility_findings
    
    if findings:
        from ifigure.widgets import dialog

        dialog.message(parent=parent, title='Model compatibility',
                       message=format_compatibility_findings(findings))
