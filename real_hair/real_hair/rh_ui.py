"""The Real Hair tab in the 3D Viewport sidebar."""
import bpy
from . import rh_props


class _Panel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Real Hair"


class RH_PT_main(_Panel, bpy.types.Panel):
    bl_label = "Real Hair"

    def draw(self, context):
        rh = context.scene.real_hair
        col = self.layout.column()
        col.prop(rh, "hair")
        col.prop(rh, "head")
        if rh.hair is None:
            col.label(text="Pick the solid hair mesh", icon='INFO')
            col.operator("real_hair.example", icon='IMPORT')
            return
        if rh.head is None:                                 # hair fused into the character: marked by colour
            box = col.box().column(align=True)
            box.label(text="Hair is part of this mesh", icon='INFO')
            box.operator("real_hair.find_hair", icon='VIEWZOOM')
            box.prop(rh, "tolerance")
            box.operator("real_hair.show_hair", icon='EDITMODE_HLT')
            box.operator("real_hair.use_selection", icon='RESTRICT_SELECT_OFF')
        row = col.row()
        row.scale_y = 1.6
        row.operator("real_hair.grow", icon='OUTLINER_OB_CURVES')
        if rh_props.groom_of(rh) is not None:
            col.prop(rh, "show_solid", toggle=True, icon='HIDE_OFF' if rh.show_solid else 'HIDE_ON')


class RH_PT_style(_Panel, bpy.types.Panel):
    bl_label = "Style"
    bl_parent_id = "RH_PT_main"

    def draw(self, context):
        rh = context.scene.real_hair
        col = self.layout.column(align=True)
        col.prop(rh, "preset", text="")
        col.separator()
        for name in ("strand_count", "strand_width", "clump", "clump_shape", "wave", "wave_len", "curl", "curl_len",
                     "flyaway", "length_var", "root_shadow"):
            col.prop(rh, name)
        col.label(text="Live: these set the hair's modifiers", icon='INFO')


class RH_PT_trace(_Panel, bpy.types.Panel):
    bl_label = "Scalp and guides"
    bl_parent_id = "RH_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        rh = context.scene.real_hair
        col = self.layout.column(align=True)
        for name in ("hairline_front", "hairline_nape", "flow", "guide_count", "grooves", "streaks", "smoothness",
                     "even_light", "seed"):
            col.prop(rh, name)
        col.separator()
        col.operator("real_hair.keep_selection", icon='PINNED')
        col.label(text="Press Grow Hair again to apply", icon='INFO')


classes = (RH_PT_main, RH_PT_style, RH_PT_trace)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
