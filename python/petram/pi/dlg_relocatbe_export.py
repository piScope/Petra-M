import os

import wx
from wx.lib.scrolledpanel import ScrolledPanel


def ask_relocatable_export_paths(parent, model, destination):
    """
    Return confirmed export-only input paths, or None if canceled.
    """
    groups = {}
    for node in model.walk():
        if node.relocatable_input_attribute is None:
            continue
        source = node.get_datasource_path()
        if source is not None:
            if node.relocatable_input_is_directory:
                directory, filename = source, None
            else:
                directory, filename = os.path.split(source)
            groups.setdefault(directory, []).append((node, filename))
    if not groups:
        return {}

    dialog = RelocatableExportDialog(parent, model, destination, groups)
    try:
        if dialog.ShowModal() == wx.ID_OK:
            return dialog.input_paths
        return None
    finally:
        dialog.Destroy()


class RelocatableExportDialog(wx.Dialog):
    def __init__(self, parent, model, destination, groups):
        super().__init__(parent, title='Input directory mappings',
                         style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        self.model = model
        self.destination = destination
        self.rows = []

        layout = wx.BoxSizer(wx.VERTICAL)
        instruction = wx.StaticText(
            self, label=f'Export directory: {destination}\n\n'
                        'Set each exported input directory relative to {source}. '
                        'The export references the inputs in place.')
        instruction.Wrap(650)
        layout.Add(instruction, 0, wx.EXPAND | wx.ALL, 10)

        panel = ScrolledPanel(self)
        directories = wx.BoxSizer(wx.VERTICAL)
        for directory, files in sorted(groups.items()):
            label = wx.StaticText(panel, label=f'Current directory: {directory}')
            label.Wrap(630)
            directories.Add(label, 0, wx.EXPAND | wx.BOTTOM, 4)

            relative = os.path.relpath(directory, destination).replace(os.sep, '/')
            default = '{source}' if relative == '.' else '{source}/' + relative
            row = wx.BoxSizer(wx.HORIZONTAL)
            row.Add(wx.StaticText(panel, label='Exported directory'), 0,
                    wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
            control = wx.TextCtrl(panel, value=default)
            row.Add(control, 1, wx.EXPAND)
            directories.Add(row, 0, wx.EXPAND | wx.BOTTOM, 4)
            filenames = sorted({filename for _, filename in files
                                if filename is not None})
            if any(filename is None for _, filename in files):
                filenames.append('restart solution directory')
            affected = wx.StaticText(panel, label=', '.join(filenames))
            affected.Wrap(630)
            directories.Add(affected, 0, wx.EXPAND | wx.BOTTOM, 12)
            self.rows.append((control, files))

        panel.SetSizer(directories)
        panel.SetupScrolling(scroll_x=False)
        layout.Add(panel, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 10)
        layout.Add(self.CreateStdDialogButtonSizer(wx.OK | wx.CANCEL), 0,
                   wx.EXPAND | wx.ALL, 10)
        self.SetSizer(layout)
        self.SetSize((700, min(570, 220 + 100 * len(groups))))
        self.CentreOnParent()
        self.Bind(wx.EVT_BUTTON, self.on_apply, id=wx.ID_OK)
        self.rows[0][0].SetFocus()

    def on_apply(self, event):
        input_paths = {}
        for control, files in self.rows:
            directory = control.GetValue().strip().rstrip('/')
            for node, filename in files:
                input_paths[id(node)] = (directory if filename is None
                                         else f'{directory}/{filename}')
        try:
            self.model.relocatable_export_inputs(self.destination, input_paths)
        except ValueError as error:
            wx.MessageBox(str(error), 'Invalid input mapping', wx.OK | wx.ICON_ERROR, self)
            return
        self.input_paths = input_paths
        self.EndModal(wx.ID_OK)
