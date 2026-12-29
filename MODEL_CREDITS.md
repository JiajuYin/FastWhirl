# Asset & Model Credits

| Asset | Path | Attribution & License |
| :--- | :--- | :--- |
| **BrainCo Revo3 Hand** | [Revo3 source](assets/hand/revo3/source/revo3_system) | Unmodified URDF, MJCF and meshes from [BrainCo](assets/hand/revo3/source/UPSTREAM.json). |
| **Revo3 Compact Newton USD** | [Training USD](assets/hand/revo3/usd) | Generated from the vendored Revo3 URDF via Isaac Lab v3.0.0 Newton asset conversion. |
| **Revo3 Actuator System ID** | `RevoSysID/` ([BrainCoTech/RevoSysID](https://github.com/BrainCoTech/RevoSysID)) | Git submodule providing closed-loop 21-DoF actuator & joint dynamics identification and pre-identified SI-unit assets (MIT License). |
| **65 mm analytic sphere** | [`sphere65`](assets/objects/sphere65) | Surface colors and markings adapted from ETH Zurich RSL [ViserDexSplats](https://huggingface.co/datasets/leggedrobotics/ViserDexSplats) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Source revision and checksums](assets/objects/sphere65/SOURCE.json). |

## Object meshes

The [object library](assets/objects) contains scaled meshes with convex collision hulls.
The project code license does not replace the original asset terms.

| Collection | Objects |
| --- | --- |
| YCB (Calli et al., ICAR 2015) | `apple`, `baseball`, `lemon`, `peach`, `soup_can` |
| TWIRL | `ball`, `cylinder`, `flowerpot`, `octagonal_prism` |

The [rounded die](assets/objects/rounded_die) is adapted from
[Glowbox 3D's wooden die](https://sketchfab.com/3d-models/none-03c7f64e5fdd4786862b4828b9dbe9e8)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It was scaled,
recolored and given a convex collision hull.

<details>
<summary>Original mesh filenames</summary>

| Object | Source file |
| --- | --- |
| `apple` | `013_apple.obj` |
| `ball` | `02_ball_60mm.stl` |
| `baseball` | `055_baseball.obj` |
| `cylinder` | `01_cylinder_60x70mm.stl` |
| `flowerpot` | `03_flowerpot_sapota_74x77x68mm.stl` |
| `lemon` | `014_lemon.obj` |
| `octagonal_prism` | `04_octagonal_prism_64x75mm.stl` |
| `peach` | `015_peach.obj` |
| `soup_can` | `005_tomato_soup_can.obj` |

</details>

## Evaluation objects

The [evaluation manifest](evaluate/manifest.json) uses the following meshes,
scaled for in-hand manipulation and packaged as USD assets with convex collision hulls.

| Objects | Source |
| --- | --- |
| `orange`, `pear` | YCB (Calli et al., ICAR 2015), `017_orange.obj` and `016_pear.obj` |
| `egad_d3` | EGAD (Morrison et al., RA-L 2020), via TWIRL's `opt1_egad_d3_65mm.stl` |
| `milk_carton`, `pig`, `hedgehog` | [Tiny Milk by astre1l](https://sketchfab.com/3d-models/none-8074a674e27344618f1ebf3731036af0), [Piggy Bank by mistour](https://sketchfab.com/3d-models/none-d4387ba82d8f4dda85826ee5815640b9), [Hedgehog Plush by SunnyBuns](https://sketchfab.com/3d-models/none-91716a0e862d42a492cea83d2603bb1d) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) |
| `turtle` | Google Scanned Objects, `Vtech_Roll_Learn_Turtle`, copyright 2020 Google LLC ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) |
| `dice` | A 58 mm version of Glowbox 3D's [wooden die](https://sketchfab.com/3d-models/none-03c7f64e5fdd4786862b4828b9dbe9e8) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). It shares the training die's mesh topology, with updated dimensions, materials and inertia. |
| `globe`, `daruma`, `walnut`, `dodecahedron` | Revo3 physical-object bundle, photo-based models and a numbered 60 mm dodecahedron |
| `camera`, `bunny`, `duck` | Revo3 physical-object bundle, `217_camera.glb`, `202_bunny.glb` and `duck_80pct` |
