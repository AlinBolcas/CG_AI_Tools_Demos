"""The panel's buttons."""
import os
import bpy
import numpy as np
from . import rh_build, rh_mesh

EXAMPLE = os.path.join(os.path.dirname(__file__), "example", "realHair_example.blend")


class _Step:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene.real_hair.hair is not None

    def execute(self, context):
        rh = context.scene.real_hair
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        context.window.cursor_set('WAIT')
        try:
            self.report({'INFO'}, self.run(context, rh))
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        return {'FINISHED'}


class RH_OT_grow(_Step, bpy.types.Operator):
    """Grow the groom from the solid hair: scalp, guide curves, Blender's hair nodes and the hair shader"""
    bl_idname = "real_hair.grow"
    bl_label = "Grow Hair"

    def run(self, context, rh):
        ob = rh_build.grow(context.scene, rh.hair, rh.head, rh)
        return f"{len(ob.data.curves)} guides. Comb them in Sculpt Mode; every step is a modifier on {ob.name}."


class RH_OT_find_hair(_Step, bpy.types.Operator):
    """Find the hair on a character whose hair is part of its mesh, by its colour and its place on top of the head"""
    bl_idname = "real_hair.find_hair"
    bl_label = "Find Hair"

    def run(self, context, rh):
        mask = rh_build.find_hair(rh.hair, rh.tolerance)
        return f"{int(mask.sum())} faces marked as hair. Check them with Show Hair Faces."


class RH_OT_show_hair(_Step, bpy.types.Operator):
    """Select the faces marked as hair and switch to Edit Mode, to check or correct them"""
    bl_idname = "real_hair.show_hair"
    bl_label = "Show Hair Faces"

    def run(self, context, rh):
        mask = rh_mesh.get_mask(rh.hair)
        if mask is None:
            raise ValueError("No hair is marked yet. Use Find Hair first.")
        rh_build.show_solid(rh.hair, True)
        rh.hair.data.polygons.foreach_set("select", mask)
        for ob in context.view_layer.objects:
            ob.select_set(ob == rh.hair)
        context.view_layer.objects.active = rh.hair
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type='FACE')
        return "Hair faces selected. Change the selection, then press Use Selected Faces."


class RH_OT_use_selection(_Step, bpy.types.Operator):
    """Mark the faces selected in Edit Mode as the hair"""
    bl_idname = "real_hair.use_selection"
    bl_label = "Use Selected Faces"

    def run(self, context, rh):
        mask = np.zeros(len(rh.hair.data.polygons), bool)
        rh.hair.data.polygons.foreach_get("select", mask)
        if not mask.any():
            raise ValueError("No faces are selected. Select the hair in Edit Mode first.")
        rh_mesh.set_mask(rh.hair, mask)
        return f"{int(mask.sum())} selected faces marked as hair."


class RH_OT_keep_selection(_Step, bpy.types.Operator):
    """A hair tie, a band or a clip that is part of the hair mesh: mark the faces selected in Edit Mode. \
They stay as mesh and the strands run under them. With nothing selected, nothing is kept"""
    bl_idname = "real_hair.keep_selection"
    bl_label = "Keep Selected as Mesh"

    def run(self, context, rh):
        mask = np.zeros(len(rh.hair.data.polygons), bool)
        rh.hair.data.polygons.foreach_get("select", mask)
        rh_mesh.set_mask(rh.hair, mask, rh_mesh.KEEP)
        return f"{int(mask.sum())} faces stay as mesh. Press Grow Hair to apply."


class RH_OT_example(bpy.types.Operator):
    """Bring in the example: a generated character and its solid hair, picked and ready for Grow Hair"""
    bl_idname = "real_hair.example"
    bl_label = "Load Example"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        with bpy.data.libraries.load(EXAMPLE, link=False) as (src, dst):
            dst.objects = list(src.objects)
        for ob in dst.objects:
            context.scene.collection.objects.link(ob)
        rh = context.scene.real_hair
        rh.hair = next(ob for ob in dst.objects if ob.name.startswith("exampleHair"))
        rh.head = next(ob for ob in dst.objects if ob.name.startswith("exampleHead"))
        return {'FINISHED'}


classes = (RH_OT_grow, RH_OT_find_hair, RH_OT_show_hair, RH_OT_use_selection, RH_OT_keep_selection, RH_OT_example)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
