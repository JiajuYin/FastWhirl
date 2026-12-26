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
