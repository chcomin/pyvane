# Choosing settings

pyvane's functions have no defaults for the settings that depend on the acquisition: the
segmentation's threshold and the widths of its Gaussians and size limits, which are physical
lengths, areas and volumes. Every physical setting and measure is in the unit of the data's
spacing; pyvane fixes no unit, so it works the same on capillaries in micrometres and on
arteries in millimetres. The readers of `pv.io` give the spacing in micrometres and record "um"
as the unit (`vol.unit`); when a file stores no voxel size, the spacing is 1 and the unit None.
The refinement's settings are in vessel radii, so they work at any scale and keep their defaults
(`pv.refinement.default`). How pyvane is organized, and why, is in
[design.md](design.md).

The settings evaluated for particular acquisitions are kept as presets, YAML files with one
section per function (`pv.presets.names()` lists them, `pv.presets.load` reads one). This guide
says how well they work, when to change them, and what each setting trades. It is based on
vasynth, a generator of synthetic stacks with a known vessel graph, built to match four real
acquisitions of mouse cortex. Every number below comes from those stacks, unless it says
"VessMAP" (real 2D images with manual labels).

| objective | voxel size in XY | Z step | images |
|---|---|---|---|
| Zeiss Apotome 10x/0.45, dense networks | 0.908 um | 1 um | stacks of about 50 um |
| Zeiss Apotome 10x/0.45, sparse networks | 0.908 um | 1 um | stacks of about 50 um |
| Zeiss Apotome 20x/0.8, superficial layers | 0.454 um | 1 um | stacks of about 33 um |
| Zeiss LSM confocal 10x/0.3 | 0.3308 um | 1 um | sections shrunk to about 55 um |

The 2D images are maximum projections of the same stacks, and the VessMAP crops (real
Apotome projections). Counts are per 400 x 400 um field. The evaluation logs are in vasynth
(`docs/logs/E0nn`); they are cited by id.

## What the graph gets wrong

The errors are counted by class: a **junction** missed or added, a vessel **end** missed or
added (an added end is usually a **spur**, a short branch that is an artifact of the
skeleton), a **loop** missed or added, and a **piece** (a connected part of the network) split
or merged. The main errors with the generic presets and the default refinement:

- **3D, dense 10x networks** are the hardest: about 100 of 240 junctions missed per field,
  mostly where vessels touch in the image or where the label is broken.
- **Spurs** are the most common extra: the blur along Z makes each vessel's label taller than
  wide, and its skeleton grows branches up and down.
- **Two vessels in contact** (touching in the image, at different depths or side by side)
  often become a false junction or a false loop.

## Presets

Each objective has a preset; `generic_3d` and `generic_2d` hold the single setting that worked
best across all of them, a starting point for other microscopes imaging capillaries. With an
objective's own preset, the segmentation and `extract` reproduce the evaluated pipelines; the
generic presets cost, where an objective's setting differs (vasynth E048): at 20x about 12 more
missed ends per field; on confocal about 44 more spurs; on dense 10x about 11 more missed
junctions and 5 more split pieces; in 2D on dense 10x about 13 more split pieces. In 3D the
evaluated pipelines resample the stack along Z to cubic voxels (`pv.resample_z`) and sharpen
the contrast along Z with the axial blur estimated from the stack as acquired (`axial_sigma`);
without `axial_sigma` the label is not sharpened.

### 3D

| preset | `snr_threshold` | `smoothing_sigma` (Z, Y, X) | `background_sigma` | `min_component_size` (um3) |
|---|---|---|---|---|
| `generic_3d` | 2.5 | 1.0 | 18.16 | 412 |
| `apotome_10x_dense_3d` | 2.34 | (0.5, 0.908, 0.908) | 18.16 | 412 |
| `apotome_10x_sparse_3d` | 3.72 | (0.5, 0.908, 0.908) | 18.16 | 412 |
| `apotome_20x_3d` | 4.5 | 1.0 | 18.16 | 103 |
| `confocal_10x_3d` | 2.36 | 1.0 | 33.08 | 547 |

Every 3D preset fills every enclosed hole (`max_hole_size` infinite) and has an `axial_blur`
section, the settings of `estimate_axial_sigma` (the same background as the segmentation). The
evaluated 20x pipeline averaged the background over half the width used here (a standard
deviation of 9.08 um); the wider background removed about 11 spurs and 2 missed pieces per field
in 3D and 15 spurs and 13 missed pieces in 2D, with the junctions and loops unchanged (E053).

```python
import pyvane as pv

vol = pv.io.read_czi("stack.czi", channel="488")
preset = pv.presets.load("apotome_20x_3d", unit=vol.unit)       # checks the unit of the spacing
sigma = pv.segmentation.estimate_axial_sigma(vol, **preset["axial_blur"])   # stack as acquired
label = pv.segmentation.local_threshold(pv.resample_z(vol), **preset["segmentation"],
                                        axial_sigma=sigma)
result = pv.extract(label)
pv.metrics.summary(result.graph)
```

### 2D

| preset | `snr_threshold` |
|---|---|
| `generic_2d` | 0.2 |
| `apotome_10x_dense_2d` | 0.02 |
| `apotome_10x_sparse_2d` | 0.60 |
| `apotome_20x_2d` | 0.33 |

Every 2D preset smooths by 1 um, averages the background with a standard deviation of 18.16 um,
removes components under 40 um2 and fills no hole. The thresholds are the median thresholds of
VessMAP's manual labels for each objective (E037). In 2D the threshold alone recovers the
evaluated pipeline, with gap bridging added (E044, E045). There is no confocal 2D preset.

```python
preset = pv.presets.load("apotome_20x_2d", unit=image.unit)
label = pv.segmentation.local_threshold(image, **preset["segmentation"])
result = pv.extract(label)
changed = result.label.data != label.data       # the voxels the regularization changed
```

`pv.extract` regularizes a 2D label before thinning it (`pv.segmentation.regularize_label`):
it smooths the outline by one 3x3 median, cuts ladders between vessels that barely touch, and
undoes any change larger than the local vessel width, so that the pieces of the label are never
joined or split. The regularized label is `result.label`, and its
`metadata["regularization"]` counts what changed. `pv.extract(label, regularize=False)` uses
the label as given; the presets and the refinement defaults were evaluated that way.

### Other objectives and records of a run

Start from `generic_3d` or `generic_2d` and look at the label over the image. A preset is a
dictionary, so a setting is changed by overriding its key:
`local_threshold(vol, **{**preset["segmentation"], "snr_threshold": 3.0})`. The threshold is in
units of the image's noise (the robust standard deviation of the contrast), so it carries over
between images of one objective, but not between objectives: what matters is how bright the
thinnest vessels are against the noise. For an objective with smaller voxels, lower
`min_component_size` with the voxel's size, as for 20x. The physical settings of the presets
are in micrometres: data in other units needs its own values.

`pv.presets.save(path, label, result.graph, description=...)` writes the settings a run used
(the label records its segmentation, the graph its refiner) as a preset, so a run is recorded
in the same form it is repeated from: `pv.presets.load(path)`, then `local_threshold` with its
`segmentation` and `pv.refinement.from_dict` with its `refinement`.

## Voxels and the Z axis

The graph is made on cubic voxels: from the skeleton on, everything up to the measures works in
voxels and assumes the same length along every axis. `pv.refinement.Refiner.run` (and so
`pv.extract`) and `pv.metrics.measure_edges` raise an error for a label whose voxels are not
cubes (squares in 2D), within 0.1%; `pv.resample_z` interpolates a stack along Z to the in-plane
voxel size. Three things make the Z axis different, each handled in one place:

- **Slices farther apart than the voxels are wide**: removed by `pv.resample_z`, before the
  segmentation.
- **The microscope's blur along Z**, which makes the label of a vessel taller than wide:
  measured on the label as its elongation (the label's half-height over its in-plane radius).
  The refinement's rules on whether a piece of skeleton lies inside a vessel divide lengths along
  Z by it, and so do the junction regions of the measures.
- **The refractive index and the tissue's shrinkage**, which make a step along Z in the sample
  differ from the stage's step: `axial_correction`, applied to the measures only (see Measures).

## The settings and what they trade

Every setting trades one kind of error for another; none has a value that is best for every
class. Raising or lowering one moves the errors as below.

### Segmentation (`pv.segmentation.local_threshold`)

- **`snr_threshold`**, the threshold in noise units. Higher: fewer background fragments and
  spurs, more faint vessels missed and more vessels broken into pieces. The most important
  setting after the leaf rule below.
- **`min_component_size`**, the smallest piece of label kept. Lower: more real small pieces found,
  many more background fragments kept. At 10x, 103 um3 instead of 412 finds about 3-14 fewer
  missed ends per field but adds 60-100 spurs and 30-45 false pieces; at 20x and on confocal
  206 um3 is a mild trade (E050).
- **`background_sigma`**, the standard deviation of the Gaussian that averages the local
  background. Too small a background lifts the background around the larger vessels:
  their edges fall below the threshold and break into fragments and spurs. Below 18.16 um, the
  presets' value, every objective gains many spurs and pieces: at 6.6 um, about 25-60 more spurs per
  3D field and up to 120 more in 2D. Larger values remove a few more spurs (on confocal, 33 um
  removes about 10 more per 3D field than 18.16 um) but widen the label, so the radius bias
  grows (E053).
- **`smoothing_sigma`**, the standard deviation of the pre-smoothing. It is a physical width,
  not a number of voxels: 1 um is about 1 voxel at 10x, 2.2 at 20x and 3 on confocal, and
  smoothing by 1 voxel instead adds spurs and false loops where the voxels are smaller (at 20x
  about 35 more spurs per 3D field; on confocal about 1300 more spurs, 2000 false junctions and
  1800 false loops per 3D field; E054). Less smoothing along Z (0.5 um) keeps vessels stacked in
  Z apart at 10x.
- **`axial_sigma`** (3D), the objective's axial blur, for an unsharp mask along Z. Estimate
  it from the stack as acquired (`pv.segmentation.estimate_axial_sigma`). The sharpening removes
  most of the blur above and below vessels and is the largest single gain in 3D (E027). If the
  stack has too few thin bright vessels for the estimate, `estimate_axial_sigma` raises; the
  blur can then be given by hand. The sharpened label is kept only where
  the contrast before sharpening is above 1 noise level (`signal_floor`): where a stack's
  first or last slices leave the tissue, the sharpening alone would label background there
  (real stacks, E052).

### Refinement (`pv.refinement`)

Every step but `MergeJunctionClusters` compares a length with the local vessel radius (the
distance to the background within the vessel's slice), so its setting is in radii and works at
any voxel size. The numbers below were measured with earlier defaults, which also had
`RemoveContacts` and `MergeHoleLoops` (removed in 2026-12) and, in 2D, `CollapseJunctions`. In 3D, the
steps that judge whether a piece of the skeleton stays inside a vessel divide its length along
Z by how many times taller than wide the label is.

- **`PruneBulges(min_bulge_size, min_salient_height, min_bulge_voxels)`** (2D): a side branch is
  judged by its bulge, its part of the label beyond a wall at its mouth. The outline of the branch's
  part of the label faces the background between corners, where it meets the other branches' parts.
  With two corners, the wall is the segment between them; with one, a wall through the corner across
  the branch. The bulge's depth is how far it goes beyond the wall, measured inside it, so a curved
  branch counts its whole length. The depth decides, in three bands. A bulge of fewer than
  `min_bulge_voxels` (6) voxels is a tooth of the label's staircase outline and is removed whatever
  its shape; with the default it is at most 5.74 voxels deep. A bulge at least `min_salient_height`
  (1) times the typical vessel radius of the image deep is kept whatever its shape; this is the main
  setting. The bulges in between are borderline and decided by their shape: a bulge is kept if it is
  at least `min_bulge_size` / 2 times as deep as its mean width (area / depth, both counted from the
  wall's voxel centers), 0.75 with the default, and removed if it is blunter. The code writes this
  as the bulge size, 2 (depth − ½)² / area, against `min_bulge_size` (1.5): the aspect ratio of the
  bulge doubled across its mouth, 4/π for a half disk and 2 for a band as deep as it is wide. A
  branch with no free surface lies inside the label and is always removed. A branch that owns a
  stretch of label along a side of the image (it holds most of it in the label map) is a vessel
  leaving the image and is not judged; a spur or one arm of the fork that the thinning makes at a
  cut end, which share the stretch with that branch, are judged. A removed branch's bulge is
  recorded as spurious (`Extraction.removed_voxels`); the label itself is not changed. The
  thresholds were set by eye on leaves drawn at random from 2,919 real 2D projections; for the
  borderline bulges, those below bulge size 1.27 were clear removals, those from 1.27 to 1.5 likely
  removals, and those above 1.5 (the default `min_bulge_size`) likely branches. Every definition,
  corner case and dropped alternative is in [prune_bulges.md](prune_bulges.md).
- **`PruneSpurs(min_reach)`**: a side branch is removed if it reaches less than `min_reach`
  radii out of its parent vessel, in the image plane (3D 2.0; was the 2D default with 2.5). The critical setting: a
  step of 0.5 moves the spurs by 22-58% (E033). Lower: more short real branches and junctions
  kept, many more spurs (dense 10x in 3D: from 2.5 to 1.0, about 280 more spurs per field). In
  2D, 3 removes more spurs for a few more missed junctions and ends (E044). In 3D a branch whose
  end matches an end of the graph of the label's projection along Z is kept.
- **`CollapseJunctions(max_bridge_length)`** (3D): two junctions closer than `max_bridge_length`
  times the sum of their radii become one (1.0). The merged node is placed halfway
  between them, and their other edges run together from it to where the two junctions were:
  the longer the merged edge, the farther the node lies from where the vessels branch. Higher:
  fewer junctions split in two, more close real junctions merged, and merged nodes away from the
  branch points. In 3D, 1.5 instead of 1.0 gives about 4 more missed and 7 fewer extra
  junctions per dense 10x field (E049), and 0.75 about 2 more false loops (E057).
- **`MergeJunctionClusters(max_link_length)`** (2D option): junctions joined by an edge no
  longer than `max_link_length` voxels, from node center to node center (1 + sqrt 2: a single
  path voxel, reached by straight steps or by one straight and one diagonal step), are linked,
  and each group of linked junctions becomes one node, placed at the middle of their voxels.
  Add it with `pv.refinement.default(2).insert(pv.refinement.MergeJunctionClusters(),
  before="BridgeGaps")`, which runs it once, after the pruning. It is off by default: on real
  projections, many of the merged pairs are junctions split by the thinning or vessels crossing,
  but others are two vessels touching or two real junctions close together. At the default, the
  groups are almost all pairs; longer links make groups of three or more junctions, whose merge
  compounds errors, steadily more common.
- **`BridgeGaps(max_gap, max_angle, min_elongation, both_elongated)`**: two vessel ends that
  face each other across a short gap, where the segmentation broke a vessel, are joined by a
  straight edge, a bridge. In 2D, with R the image's typical vessel radius, two ends are joined
  when:
  - the gap, the part of the straight segment between the two tips outside the two branches'
    parts of the label, is at most `max_gap` R (2);
  - they are in sight of each other: within R of the segment, a branch counts only through the
    piece of its part of the label that holds its end, and another piece of it reaching between
    the two ends (a branch bending back across the gap) is in the way; no other label lies on the
    segment or within R of it, except the vessel one of the two branches leaves from (its parent
    vessel and sibling branches): the parent vessels of both may not be in the way;
  - each end points at the other within `max_angle` × (1 − gap / `max_gap`) degrees (45 at a gap
    of 0, 0 at `max_gap`), the direction of an end taken over the last 2 R of its path: the
    farther apart, the straighter the vessel must continue;
  - both branches (one with `both_elongated=False`) are at least `min_elongation` (2) times
    longer than their mean width: the part of a branch beyond the wall at its mouth, as
    `PruneBulges` measures it (half its bulge size), or the whole piece for a piece with no
    junction. A shorter piece does not show whether it continues across the gap.

  The pairs are taken by gap, each end once. The settings were set by eye on candidate bridges
  of 2,919 real projections: wider gaps and angles near the limit included wrong joins, and less
  elongated branches had unreliable directions. The bridge's path leaves the label; the
  background voxels of a tube of radius min(R, r1, r2) around it, r1 and r2 being the tips'
  distances to the background, are recorded (`Extraction.added_voxels`), and the label itself is
  not changed. The bridge is merged with the two branches into one edge marked `bridge=True`;
  `pv.refinement.bridge_runs(graph, added_voxels)` gives where the bridges lie along the merged
  paths. In 3D the earlier rule is kept for now: a gap of at most `max_gap` radii of the larger
  end (6 in `default(3)`), each end pointing at the other within 45 degrees (on real stacks, 23
  of 24 bridges checked joined a vessel visible across the break, one unclear; E052).
- **`SplitCrossings(max_bend)`** (2D option): a junction where two vessels cross in the projection
  is split into the two vessels, when their arms continue straight within `max_bend` degrees (45).
  Add it with `pv.refinement.default(2).insert(pv.refinement.SplitCrossings(),
  before="BridgeGaps")`. It is off by default: on clean labels it is right about 85% of the time,
  but it splits real junctions where the label is noisy (E042), and on real projections a
  crossing often cannot be told from a junction (of 12 splits checked, 7 were clear crossings
  and 5 could not be told; E052).
- **`CutDippedZBridges(min_dip)`** (3D option, for dense stacks): an edge between two junctions
  that runs mostly along Z, along which the image contrast dips by at least `min_dip` (0.5) of
  the smaller peak beside the dip, is cut: the blur between two vessels stacked in Z. Add it
  with `pv.refinement.default(3).insert(pv.refinement.CutDippedZBridges(),
  before="PruneSpurs")`, and pass `pv.extract(label, refiner=..., contrast=...)` the
  contrast the label was thresholded on (`pv.segmentation.local_contrast` of the resampled
  stack, then `pv.segmentation.sharpen_axially` if the label was sharpened). On vasynth's dense
  10x and confocal stacks it removes about 20 false junctions and 10 false loops per field for
  about 1-3 more missed junctions or split pieces; on sparse 10x and 20x it changes little
  (E030, E051). On real stacks most of its confocal cuts were links between vessels at two
  depths, but on a dense 10x stack several cuts split real vessels diving along Z whose
  brightness varies along them: check its cuts (`result.decisions`, action "cut_z_bridge") on
  your data before relying on it. Lower `min_dip`: more cuts, more split vessels.
- `MergeDegreeTwo`, `PlaceLeafTips` (3D) and `MarkBorder` (3D) have no setting of their own:
  nodes with two edges are merged, vessel ends are moved to where the vessel ends, and ends on the
  image's sides are flagged (`border=True`). In 2D the refiner flags them itself. `PlaceLeafTips` also removes a leaf that climbs along Z off the
  vessel's axis and is left with nothing outside its junction once that part is cut: a spur of
  the blur that the pruning kept. On confocal stacks this removes about 26 false vessel ends per
  field, on dense 10x about 6 (E058).

## Measures

- **Lengths and radii** are measured on a smoothed centerline (`pv.metrics.measure_edges`), in
  the unit of the spacing. The refinement stores the centerline on each edge (`smoothed_path`);
  `measure_edges` only adds measures and leaves the nodes and paths as they are. A vessel end's
  centerline stops where the skeleton stops, about one radius before the end of the label, so
  each free end shortens its vessel by about one radius.
  Length densities were within 2% of the true ones on the Apotome stacks and 7-12% high on
  confocal, measured when the free ends were still continued to the end of the label; without
  that continuation, total lengths are 0.6-3% lower on real 2D and 3D labels.
- **Radii are too large**: the radius is the label's half-width, which is larger than the
  vessel's by 16-51% in 3D (E036) and 14-41% in 2D (E044), depending on the objective and the
  threshold. Compare radii between images of one objective and threshold, not as absolute
  values.
- **The Z step.** The stack's Z spacing is the stage's step. When the mounting medium's
  refractive index differs from the immersion's (an air objective into a medium of index about
  1.4), the focus moves farther than the stage; the tissue may also have shrunk.
  `axial_correction` (in `read_czi`, or `vol.with_axial_correction(1.4)`) multiplies the Z
  distances of the measures only. Everything else works on the resampled stack in the units
  the microscope records, so the graph does not depend on the correction, and it can be left at
  1 when it is unknown (E049). Only lengths along Z, tortuosities, volumes and densities per
  volume change with it.
- **Tortuosity.** Each edge's `tortuosity` is its length divided by the distance between its
  ends, and `pv.metrics.mean_tortuosity` averages it weighted by length. It grows with how long
  the edge is. `pv.metrics.line_fit_tortuosity(graph, scale)` measures bending at one scale
  instead: the mean distance of the centerline to straight lines fitted within windows of size
  `scale`, in the unit of the spacing; it is NaN when no edge is longer than `scale` / sqrt(2).
- **Densities** (`pv.metrics.summary`, `length_density`, `branch_point_density`) are per volume
  in 3D and per area in 2D, in the unit of the spacing, which `summary` reports as `unit`. For
  micrometres, multiply the length density by 10^6 for mm per mm3 (by 10^3 for mm per mm2 in 2D)
  and the branch-point density by 10^9 for branch points per mm3 (by 10^6 per mm2). Every measure
  takes a region of interest (`roi=`), and `pv.metrics.measure_rois` measures each region of an
  ROI image.
- **Junctions.** The region of each junction is the set of points closer to its center than its
  radius, with Z distances divided by the label's elongation
  (`pyvane.label_geometry.inside_junction`). The refinement records on each edge how many skeleton
  voxels lie inside the junctions at its two ends (`junction_trim`), and `measure_edges` the
  junction's `radius` and the length of each edge outside the junctions
  (`length_outside_junctions`). The radius is measured only outside
  the junctions: `radii` is NaN inside them (a point of the smoothed path counts with its
  nearest skeleton voxel), and an edge lying entirely inside them, as short edges
  between close junctions do, gets no `mean_radius`, `min_radius` or `max_radius` (NaN), since the
  label there is the junction's. `mean_radius` weights each edge by its length outside the
  junctions, and `pv.graph.map_label_to_centerline(..., junctions=True)` assigns the label around
  them to the junctions.

## Known limitations

- **Regularization in 3D.** 3D labels are not regularized: the loops of a 3D label are tunnels,
  which the ladder cuts do not detect yet.
- **Real images.** On VessMAP's real projections, the graph finds 55-65% of the manually
  labelled junctions, and 71-81% of its junctions are in the manual labels; two annotators
  agree with each other far better (E044). Faint vessels that annotators draw are missed.
- **Branches leaving through the top or bottom of the stack.** A branch cut by the top or
  bottom face whose reach in the image plane is short is removed: its skeleton stops before
  the face, and it cannot be told from the spurs that the blur along Z grows on vessels lying
  near the face.
- **Holes in the label.** The refinement keeps every loop of the skeleton. Where the label has a
  hole, the skeleton goes around it, and the graph has two edges between the same junctions or
  an edge from a junction to itself. In 2D the label regularization fills most small holes; 3D
  labels are not regularized yet, so these loops stay in 3D graphs.
- **Edges of the image.** In 2D, each stretch of label along a side of the image is given to the
  branch holding most of it, which is flagged as a border end; a vessel whose skeleton turns away
  just before the side is flagged at its inward end, and a vessel running along a side is flagged
  at the end that holds most of the side. In 3D, a vessel leaving the image at a steep angle may not
  be flagged as a border end, and a vessel running along an edge may have one end flagged.
- **Gaps in tall labels.** In labels much taller than wide (confocal), vessel ends are left a
  few voxels above or below the vessel's axis, and `BridgeGaps` misses breaks it closes in
  rounder labels.
- **Tears and holes in the tissue.** Next to a large dark region (a tear, a fold, the edge of
  the section), the local background drops, the tissue along its rim is labelled, and the graph
  has a dense false mesh there (1 of 18 real stacks checked, E052). Crop such regions out or
  discard the graph there.
- **Large vessels.** Vessels much wider than the capillaries (pial or penetrating vessels at
  20x and on confocal) have wide, irregular labels whose skeleton is a mesh of edges and
  parallel lines instead of one centerline (E052). Their junctions, loops and lengths are not
  reliable.
