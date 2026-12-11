"""Materials: the strands (Principled Hair, coloured from the solid hair) and the scalp under them."""
import bpy
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722])
TINT = "Root shadow"               # the scalp material's node that the panel's slider sets


def even_light(C, amount):
    """Generated textures have light and shadow painted in, and the hair shader adds its own. Pull
    each colour's brightness towards the typical brightness by amount (0 keeps the texture as it is)."""
    lum = C @ LUMA + 1e-5
    target = np.exp((1 - amount) * np.log(lum) + amount * np.log(np.median(lum)))
    return np.clip(C * (target / lum)[..., None], 0, 1)


def _fresh(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    return mat, mat.node_tree.nodes, mat.node_tree.links


def hair_material(name):
    """Principled Hair with its colour read from the strands (the hair_color attribute). A little
    darker at the root, a touch lighter at the tip, and every strand slightly different."""
    mat, n, l = _fresh(name)
    out = n.new("ShaderNodeOutputMaterial")
    hair = n.new("ShaderNodeBsdfHairPrincipled")
    hair.parametrization = 'COLOR'
    for key, value in (("Roughness", 0.22), ("Radial Roughness", 0.35), ("Coat", 0.0), ("IOR", 1.55),
                       ("Random Roughness", 0.15)):
        hair.inputs[key].default_value = value
    colour = n.new("ShaderNodeAttribute")
    colour.attribute_name = "hair_color"
    strand = n.new("ShaderNodeHairInfo")
    root = n.new("ShaderNodeMapRange")                      # 0.75 at the root, 1 from a fifth of the way
    root.interpolation_type = 'SMOOTHSTEP'
    root.inputs["From Max"].default_value = 0.2
    root.inputs["To Min"].default_value = 0.75
    tip = n.new("ShaderNodeMapRange")                       # up to 1.1 over the last half
    tip.interpolation_type = 'SMOOTHSTEP'
    tip.inputs["From Min"].default_value = 0.5
    tip.inputs["To Min"].default_value = 1.0
    tip.inputs["To Max"].default_value = 1.1
    each = n.new("ShaderNodeMapRange")                      # 0.85 to 1.15 per strand
    each.inputs["To Min"].default_value = 0.85
    each.inputs["To Max"].default_value = 1.15
    gain = n.new("ShaderNodeMath")
    gain.operation = 'MULTIPLY'
    gain2 = n.new("ShaderNodeMath")
    gain2.operation = 'MULTIPLY'
    tint = n.new("ShaderNodeVectorMath")
    tint.operation = 'SCALE'
    l.new(strand.outputs["Intercept"], root.inputs["Value"])
    l.new(strand.outputs["Intercept"], tip.inputs["Value"])
    l.new(strand.outputs["Random"], each.inputs["Value"])
    l.new(root.outputs["Result"], gain.inputs[0])
    l.new(tip.outputs["Result"], gain.inputs[1])
    l.new(gain.outputs[0], gain2.inputs[0])
    l.new(each.outputs["Result"], gain2.inputs[1])
    l.new(colour.outputs["Color"], tint.inputs[0])
    l.new(gain2.outputs[0], tint.inputs["Scale"])
    l.new(tint.outputs[0], hair.inputs["Color"])
    l.new(hair.outputs[0], out.inputs["Surface"])
    for i, node in enumerate(n):
        node.location = (i % 4 * 240, -(i // 4) * 260)
    mat.diffuse_color = (0.15, 0.1, 0.07, 1)
    return mat


def scalp_material(name, skin, root, tint):
    """The scalp under the hair. Where hair roots it is skin shaded towards the root colour (as real
    scalp is under its hair), so thin places read as depth and not as bare skin; it fades out at
    the hairline. On a character whose head had no skin under the hair it is that skin."""
    mat, n, l = _fresh(name)
    out = n.new("ShaderNodeOutputMaterial")
    surface = n.new("ShaderNodeBsdfPrincipled")
    surface.inputs["Roughness"].default_value = 0.8
    mix = n.new("ShaderNodeMix")
    mix.name = TINT
    mix.data_type = 'RGBA'
    mix.inputs["Factor"].default_value = tint
    mix.inputs["A"].default_value = (*skin, 1.0)
    mix.inputs["B"].default_value = (*root, 1.0)
    where = n.new("ShaderNodeAttribute")
    where.attribute_name = "rh_root"
    fade = n.new("ShaderNodeMapRange")
    fade.interpolation_type = 'SMOOTHSTEP'
    fade.inputs["From Min"].default_value = 0.25
    fade.inputs["From Max"].default_value = 0.9
    l.new(mix.outputs["Result"], surface.inputs["Base Color"])
    l.new(where.outputs["Fac"], fade.inputs["Value"])
    l.new(fade.outputs["Result"], surface.inputs["Alpha"])
    l.new(surface.outputs[0], out.inputs["Surface"])
    for i, node in enumerate(n):
        node.location = (i * 240, 0)
    mat.diffuse_color = (*skin, 1.0)
    return mat
