# Real Hair. Copyright (C) 2026 Arvolve Ltd.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn the solid hair of a generated character into an editable Blender groom."""
from . import rh_props, rh_ops, rh_ui


def register():
    rh_props.register()
    rh_ops.register()
    rh_ui.register()


def unregister():
    rh_ui.unregister()
    rh_ops.unregister()
    rh_props.unregister()
