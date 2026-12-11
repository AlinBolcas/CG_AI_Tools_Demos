"""The panel's settings. Style sliders write straight into the groom's modifiers, live."""
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from . import rh_build, rh_groom, rh_look

D = rh_build.DEFAULTS
_busy = [False]                    # a preset sets many sliders: restyle once, at the end


def _is_mesh(self, ob):
    return ob.type == 'MESH'


def groom_of(rh):
    return bpy.data.objects.get(rh_build.names(rh.hair)["groom"]) if rh.hair else None


def _restyle(self, context):
    ob = groom_of(self)
    if ob is not None and not _busy[0]:
        rh_groom.apply_style(ob, self)


def _preset(self, context):
    _busy[0] = True
    for key, value in rh_groom.PRESETS[self.preset].items():
        setattr(self, key, value)
    _busy[0] = False
    _restyle(self, context)


def _root_shadow(self, context):
    mat = bpy.data.materials.get(rh_build.names(self.hair)["scalp_mat"]) if self.hair else None
    if mat is not None:
        mat.node_tree.nodes[rh_look.TINT].inputs["Factor"].default_value = self.root_shadow


def _show_solid(self, context):
    if self.hair is not None:
        rh_build.show_solid(self.hair, self.show_solid)


class RealHairSettings(bpy.types.PropertyGroup):
    hair: PointerProperty(type=bpy.types.Object, poll=_is_mesh, name="Hair",
                          description="The solid hair mesh. If the hair is part of the character's mesh, pick the character")
    head: PointerProperty(type=bpy.types.Object, poll=_is_mesh, name="Head",
                          description="The head or body the hair sits on, when the hair is its own object. "
                                      "Leave empty when the hair is part of the mesh above: it is then found by colour")
    tolerance: FloatProperty(name="Colour tolerance", default=D["tolerance"], min=0.5, max=12.0,
                             description="How far from the hair colour a face may be and still count as hair")
    hairline_front: FloatProperty(name="Hairline front", default=D["hairline_front"], min=-0.6, max=1.2, subtype='ANGLE',
                                  description="Lowest the hair may root over the forehead. Above it the solid hair decides")
    hairline_nape: FloatProperty(name="Hairline nape", default=D["hairline_nape"], min=-1.4, max=0.6, subtype='ANGLE',
                                 description="Lowest the hair may root at the back of the neck")
    flow: EnumProperty(name="Hair grows", default=D["flow"], items=[
        ('AUTO', "Automatic", "From a parting or the crown, or towards a ponytail: read from the shape"),
        ('SWEPT', "Swept back", "Always from the front hairline backwards (short swept back hair)")])
    grooves: FloatProperty(name="Sculpted grooves", default=D["grooves"], min=0.0, max=3.0,
                           description="How much the strand direction follows grooves and locks in the shape")
    streaks: FloatProperty(name="Painted streaks", default=D["streaks"], min=0.0, max=3.0,
                           description="How much the strand direction follows streaks painted in the texture")
    smoothness: IntProperty(name="Smoothness", default=D["smoothness"], min=0, max=40,
                            description="Smoothing of the strand direction over the surface")
    guide_count: IntProperty(name="Guides", default=D["guide_count"], min=50, max=8000,
                             description="Guide strands to trace. More guides follow the shape more closely")
    seed: IntProperty(name="Seed", default=D["seed"], min=0)
    even_light: FloatProperty(name="Remove painted light", default=D["even_light"], min=0.0, max=1.0,
                              description="Generated textures have light and shadow painted in. Take part of it out, the hair shader adds its own")
    preset: EnumProperty(name="Style", update=_preset, items=[
        ('STRAIGHT', "Straight", ""), ('WAVY', "Wavy", ""), ('CURLY', "Curly", ""), ('COILY', "Coily", "Tight coils")])
    strand_count: IntProperty(name="Strands", default=D["strand_count"], min=100, max=400000, update=_restyle)
    strand_width: FloatProperty(name="Thickness", default=D["strand_width"], min=0.1, max=10.0, update=_restyle)
    clump: FloatProperty(name="Clump", default=D["clump"], min=0.0, max=1.0, update=_restyle)
    clump_shape: FloatProperty(name="Clump shape", default=D["clump_shape"], min=0.05, max=3.0, update=_restyle,
                               description="Low: strands clump from near the root. High: only at the tips")
    wave: FloatProperty(name="Wave", default=D["wave"], min=0.0, max=0.5, update=_restyle)
    wave_len: FloatProperty(name="Wave length", default=D["wave_len"], min=0.05, max=4.0, update=_restyle)
    curl: FloatProperty(name="Curl", default=D["curl"], min=0.0, max=0.3, update=_restyle)
    curl_len: FloatProperty(name="Curl length", default=D["curl_len"], min=0.02, max=2.0, update=_restyle)
    flyaway: FloatProperty(name="Flyaways", default=D["flyaway"], min=0.0, max=0.5, update=_restyle,
                           description="Loose strands that leave the shape. 0 keeps every strand in place")
    length_var: FloatProperty(name="Uneven ends", default=D["length_var"], min=0.0, max=0.9, update=_restyle)
    root_shadow: FloatProperty(name="Root shadow", default=D["root_shadow"], min=0.0, max=1.0, update=_root_shadow,
                               description="Shade the scalp between the roots towards the hair colour, so thin places do not read as bare skin")
    show_solid: BoolProperty(name="Show solid hair", default=False, update=_show_solid)


def register():
    bpy.utils.register_class(RealHairSettings)
    bpy.types.Scene.real_hair = PointerProperty(type=RealHairSettings)


def unregister():
    del bpy.types.Scene.real_hair
    bpy.utils.unregister_class(RealHairSettings)
