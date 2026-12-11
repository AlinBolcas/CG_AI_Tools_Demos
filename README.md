# CG AI Tools: Demos

Small working prototypes from [Arvolve](https://arvolve.ai)'s character and 3D pipeline. Each one takes what an AI
3D generator gives (one sealed, textured mesh) a step closer to a production asset, and keeps the artist in control.
Every folder stands on its own, runs in Blender 5.2, and says plainly what it cannot do yet.

| | |
|---|---|
| [![Real Hair](real_hair/images/realhair_six_styles.jpg)](real_hair/realhair_README.md) | **[Real Hair](real_hair/realhair_README.md)**<br>Solid AI hair in, an editable Blender groom out: guide curves, Blender's hair nodes and a hair shader. Six styles, about 30 s each.<br><sub>Working prototype, v2.0</sub> |
| [![AI Brush](ai_brush/images/aibrush_before_target_after.jpg)](ai_brush/aibrush_README.md) | **[AI Brush](ai_brush/aibrush_README.md)**<br>An AI refiner proposes a detailed surface for your sculpt; you paint it on, stroke by stroke, only where you want it.<br><sub>Exploratory, runs on Hi3D v1.0</sub> |

## Where they come from: BoxBots

BoxBots is a VR boxing game we are building for Meta Quest. Its robots start as concept art, become
[Tripo](https://www.tripo3d.ai) models, and are then rebuilt by code as real parts, with actuators, a battery and
wiring inside, so the robot on screen is one that could be built.

![The approved concept beside the robot rebuilt by code](images/boxbots_concept_vs_built.jpg)

## The idea behind them

Generators are strongest as fully automatic pipelines. These tools are about the other half: when an artist wants
to step in, they get a handle at every depth, from one click to every bone and strand.

Related: [Artopo](https://arvolve.ai/artopo), our Blender retopology add-on (its showcase models are Tripo models),
and [ArX](https://arvolve.ai/arx), the system these were built with.

## Licence

GPL-3.0-or-later (`LICENSE`), as Blender add-ons are. AI Brush uses Hi3D v1.0 under its own licence:
Powered by [Hi3D 1.0](http://hi3d.ai/). Arvolve Ltd, 2026.
