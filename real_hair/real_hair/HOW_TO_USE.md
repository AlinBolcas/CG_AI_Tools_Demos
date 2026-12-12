# Real Hair: how to use

Real Hair turns the solid hair of a generated character into a Blender groom you can edit: guide
curves, Blender's own hair nodes as modifiers, and a Principled Hair shader. Nothing leaves your
machine and no AI runs.

Tested in Blender 5.2. Render with Cycles.

## Install

Edit > Preferences > Get Extensions, the arrow menu, Install from Disk, pick the ZIP.
The panel is in the 3D Viewport sidebar (press N): the Real Hair tab.

## Try the example

With no hair picked, the panel shows Load Example. It brings in a generated character and its
solid hair, already picked. Press Grow Hair.

## Hair as its own mesh on a head

1. Hair: pick the solid hair mesh. Head: pick the head or body it sits on.
2. Press Grow Hair. It takes about half a minute.

## Hair that is part of the character's mesh

1. Hair: pick the character. Leave Head empty.
2. Press Find Hair. It marks the hair by its colour, starting at the top of the head.
3. Press Show Hair Faces to check. Correct the selection by hand if needed, then Use Selected Faces.
4. Press Grow Hair. The scalp under the hair is rebuilt, because the mesh has none.

Hair close to skin colour (blonde on fair skin) can take skin with it: lower Colour tolerance to
about 2 and press Find Hair again. A hat on top of the head hides the hair colour from Find Hair:
select the hair by hand.

## What you get

- `<name>_groom_CRV`: the groom. Its own curves are the guides: comb them in Sculpt Mode and the
  hair follows. Every step is a modifier you can change or remove: Fill between guides, Clumps,
  Curls, Waves, Flyaways, Uneven ends, Strand thickness, Keep above scalp, Keep off body.
- `<name>_scalp_GEO`: the scalp the hair is attached to. It shades the skin between the roots.
- The solid hair is hidden, never deleted. Show solid hair brings it back.

Save the file: it opens on any machine with Blender 5.2, without the add-on.

## Style

The Style sliders set the modifiers live. Straight, Wavy, Curly and Coily are starting points.
Flyaways at 0 keeps every strand in place.

## Scalp and guides

Change these, then press Grow Hair again.

- Hairline front, Hairline nape: the lowest the hair may root. Raise the front value if hair roots
  on the forehead.
- Hair grows: Automatic reads partings, crowns and ponytails from the shape. Swept back is for
  hair combed back from the forehead with no parting.
- Guides: more guides follow the solid more closely.
- Sculpted grooves, Painted streaks: what the strand direction listens to.
- Smoothness: how far the strand direction is evened out over the surface. Raise it to about 30
  for sleek hair pulled back into a ponytail or a bun. Keep it low for curls.
- Remove painted light: generated textures have light and shadow painted in.
- Keep Selected as Mesh: for a hair tie, a band or a clip that is part of the hair mesh. Select
  its faces in Edit Mode and press it. They stay as mesh and the strands run under them.

## Limits

- It follows the surface of the solid. Braids and buns keep their outline, not their weave.
- The hairline and the parting follow the solid too, lumps included.
- A curl that rests on the skin in the solid comes out as a flat wisp there. Trim or comb those guides.
- On a character with fused hair, only the scalp is rebuilt. Where long hair lay on the shoulders
  or the chest, the body under it has a hole.
- Working copies are thinned to 150,000 faces, so very fine sculpted detail is averaged.
- The character should stand upright with Z up.
