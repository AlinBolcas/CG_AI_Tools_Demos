# Real Hair

AI 3D generators give hair as a solid shell. Real Hair turns that shell into a groom you can edit in Blender: guide
curves you can comb, Blender's own hair nodes as modifiers (fill, clumps, curls, waves, flyaways), and a Principled
Hair shader. No AI runs inside it and nothing leaves your machine.

![The solid hair from the generator (left) and the groom grown from it (right)](images/realhair_solid_to_groom.jpg)

![Six styles, each grown from its own solid mesh on the same base](images/realhair_six_styles.jpg)

The base character and the six hairstyles were made with Tripo from our own concept images; each style is a separate
solid mesh fitted to the head, the way a generator delivers it.

## Run it

- Blender 5.2. Zip the `real_hair` folder, then Edit > Preferences > Get Extensions > Install from Disk.
- 3D Viewport sidebar (N) > Real Hair. Pick the hair and the head, press Grow Hair, or press Load Example first to try
  it on the character in the pictures. Full steps:
  [`real_hair/HOW_TO_USE.md`](real_hair/HOW_TO_USE.md).
- Self-check: `blender -b --factory-startup --python tests/rh_check.py` from this folder (prints `RH_CHECK PASSED`).

## Hair fused into the body

When the hair is part of the character's mesh, Find Hair marks it by colour and the scalp under it is rebuilt.
Works on five of our six test busts at the default setting; blonde on fair skin needs a lower Colour tolerance.

## Limits

- It follows the surface of the solid: braids and buns keep their outline, not their weave.
- On fused hair, the body under long hair (shoulders, chest) is left with a hole.
- Working copies are thinned to 150,000 faces, so very fine sculpted detail is averaged.
- Seen close: a small swirl at the long style's parting and a flat wisp on the curly style's cheek.
- The ponytail's tie is marked by hand, and its pulled-back sides need Smoothness 30.
- Tested on one generator's output so far.

The pictures are Cycles renders, 512 samples, no denoiser.
