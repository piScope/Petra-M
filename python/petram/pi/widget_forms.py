import os
import wx
import wx.adv
from PIL import Image, ImageOps

import logging
logging.getLogger('PIL').setLevel(logging.WARNING)

img_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'icon')
bmp_data = {}


def _get_form_bitmap(name, dark):
    light_key = (name, False)
    if light_key not in bmp_data:
        path = os.path.join(img_path, 'form_' + name + '.png')
        with Image.open(path) as source:
            width, height = source.size
            preview = source.resize((int(width * 33 / height), 33),
                                    resample=Image.LANCZOS).convert("RGB")
        image = wx.Image(*preview.size)
        image.SetData(preview.tobytes())
        bmp_data[light_key] = image.ConvertToBitmap()
    key = (name, dark)
    if key not in bmp_data:
        image = bmp_data[light_key].ConvertToImage()
        pixels = Image.frombytes("RGB", (image.GetWidth(), image.GetHeight()),
                                 image.GetData())
        image.SetData(ImageOps.invert(pixels).tobytes())
        bmp_data[key] = image.ConvertToBitmap()
    return bmp_data[key]


class WidgetForms(wx.Panel):
    CScheme = "custom"

    def __init__(self, parent, id, *args, **kwargs):
        wx.Panel.__init__(self, parent, id)

        sizer1 = wx.BoxSizer(wx.HORIZONTAL)
        sizer2 = wx.BoxSizer(wx.VERTICAL)
        self.SetSizer(sizer1)
        sizer1.Add(sizer2, 1, wx.EXPAND)

        bcb = wx.adv.BitmapComboBox(self, pos=(25, 25), size=(200, -1))

        self.bcb = bcb

        setting = kwargs.pop("setting")
        self.choices_cb = setting['choices_cb']

        choices = ["no integrator available"]
        self._current_choices = ["no integrator available"]
        self._value = "no integrator available"

        self.SetChoices(choices, index=0)

        self.Bind(wx.EVT_COMBOBOX, self.onHit, self.bcb)
        self.Bind(wx.EVT_COMBOBOX_DROPDOWN, self.onDropDown, self.bcb)

        sizer2.Add(self.bcb, 1, wx.EXPAND | wx.ALL, 1)

    def custom_recolor(self):
        """
        Update formula previews in place for the current appearance.
        """
        dark = wx.SystemSettings.GetAppearance().IsDark()
        for index in range(self.bcb.GetCount()):
            name = self.bcb.GetClientData(index)
            self.bcb.SetItemBitmap(index, _get_form_bitmap(name, dark))
        self.bcb.Refresh()

    def onHit(self, evt):
        sel = self.bcb.GetValue()
        self._value = sel
        self.GetParent().send_event(self, evt)

    def GetValue(self):
        sel = self.bcb.GetValue()
        self._value = sel
        return sel

    def SetValue(self, value):
        self._value = value
        ch = self.choices_cb()
        self.SetChoices(ch)

    def onDropDown(self, evt):
        sel = self._value

        ch = self.choices_cb()
        if sel in ch:
            idx = ch.index(sel)
        else:
            idx = 0
        self.SetChoices(ch, index=idx)

    def SetChoices(self, choices, index=-1):
        sel = self._value

        if len(choices) == 0:
            choices = ["no integrator available"]
            sel = "no integrator available"
            self._value = "no integrator available"

        self.bcb.Clear()

        dark = wx.SystemSettings.GetAppearance().IsDark()
        for choice in choices:
            name = "none" if choice == "no integrator available" else choice
            self.bcb.Append(choice, _get_form_bitmap(name, dark), name)

        self._current_choices = choices

        if index != -1:
            self.bcb.SetSelection(index)
        else:
            if sel in choices:
                index = choices.index(sel)
            elif sel == "no integrator available":
                index = 0
            else:
                index = 0
            self.bcb.SetSelection(index)
