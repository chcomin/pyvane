# pyvane's design

This document describes how pyvane is organized and the rules its code follows, with the
evaluations behind its defaults. The settings, what each one trades and the known limitations
are in [guide.md](guide.md). The evaluations were made with vasynth, a generator of synthetic
stacks with a known vessel graph built to match real acquisitions of mouse cortex; its logs are
cited by id (E0nn).

## 1. Principles

- **One interface for 2D and 3D.** The same functions and classes take a 2D image or a 3D stack.
  Each refinement step declares the dimensions it works in, and a step without a meaning for the
  data's dimension raises an error instead of being skipped.
- **One stage, one module; one job, one function.** Reading, segmentation, skeletonization,
  graph building, refinement and measures are separate stages that can be called on their own.
  `pv.extract` chains the stages from the label to the measured graph; the segmentation stays
  outside it, because its settings depend on the acquisition and need to be checked by eye. The
  regularization of a 2D label (section 5) has no settings and is the first stage of
  `pv.extract`, which returns the regularized label so that it can be compared with the label
  given.
- **No defaults that depend on the acquisition.** The segmentation's settings are physical
  widths, areas and volumes, so its functions have no defaults; they must be
  chosen for the images at hand. The refinement's settings are in vessel radii, which carry over
  between scales, so the refiner has defaults per dimension, each backed by an evaluation.
- **Units come from the data.** Every physical setting and measure is in the unit of the
  spacing, which the Volume records (`Volume.unit`). pyvane fixes no unit. Quantities in voxels
  end in `_vox` (`skeleton_length_vox`); quantities without a suffix are physical.
- **Cubic voxels.** From the skeleton on, the code works in voxels and assumes the same length
  along every axis; the refinement and the edge measurement check it (section 3).
- **One step, one setting.** Each refinement heuristic is a step with at most one main setting,
  whose direction is documented. A step is turned off by leaving it out of the refiner; no value
  of a setting means "off". The order of the steps is the order of the lists.
- **Decisions are recorded.** Every removal, merge, join, cut or split made by the refinement is
  recorded with the value the step measured and the threshold it compared it with.
- **One definition per quantity.** The vessel radius map, the label's elongation, the junction
  regions and the length of a path are each computed by one function
  (`pyvane.label_geometry`, `pyvane.graph.paths`) that every stage uses.
- **The graph lies in the label.** Node centers and path voxels are label voxels. The only
  exception is a bridge over a gap in the label (`BridgeGaps`), whose edge is marked
  `bridge=True`; in 2D the background voxels the bridge would fill are recorded
  (`added_voxels`), and the path lies in the label with them.

## 2. Package layout

| module | contents |
|---|---|
| `pyvane.volume` | `Volume` (an array with its spacing and metadata), `resample_z`, `require_cubic_voxels` |
| `pyvane.io` | `read_image` (by suffix), `read_tiff`, `read_lsm`, `read_oib`, `read_czi`; each returns a Volume |
| `pyvane.presets` | the settings of a run saved as a YAML file; `load`, `save` |
| `pyvane.segmentation` | `local_contrast`, `noise_level`, `sharpen_axially`, `estimate_axial_sigma`, `local_threshold`, `remove_small_components`, `fill_holes`, `regularize_label` |
| `pyvane.skeletonization` | `skeletonize(label, method)` and one module per method |
| `pyvane.graph` | `build` (the raw graph), `edit` (merging nodes of degree two, adding edges), `paths` (lengths and paths of voxels), `label_map`, `draw`, `validate` |
| `pyvane.label_geometry` | measures of the label shared by the refinement and the metrics: the radius map, the elongation, the junction regions, the distance between two paths |
| `pyvane.refinement` | `Refiner`, `Context`, `Decision`, `default`, `from_dict`, and one module per step |
| `pyvane.metrics` | `edges` (`measure_edges`), `network` (densities and means, with regions of interest), `line_fit_tortuosity` |
| `pyvane.pipeline` | `extract` and its result, `Extraction` |

## 3. Data, voxels and units

A `Volume` holds the array (indexed (y, x) or (z, y, x)), the spacing (`(dy, dx)` or
`(dz, dy, dx)`) and a metadata dictionary. The readers set the spacing from the file and the
unit to "um", or the spacing to 1 and the unit to None when the file stores no size; `read_czi`
also records the objective and the channel. A plain array given with `spacing=` is turned into
a Volume by each stage.

The Z axis differs from the plane in three ways, each handled in one place:

- **Slices farther apart than the voxels are wide.** `resample_z` interpolates the stack
  linearly along z to the in-plane voxel size, before the segmentation, so the label is made on
  cubic voxels and no information is thrown away (E046). `Refiner.run` and `measure_edges` raise
  an error for a label whose voxels are not cubes within 0.1% (`require_cubic_voxels`). Running
  without resampling was compared and was not better: fewer spurs on confocal, more at 10x dense
  and 20x (E049).
- **The microscope's blur along z,** which makes the label of a vessel taller than wide. It is
  measured on the label as its elongation, the median over the skeleton of the label's
  half-height divided by its in-plane radius (`label_geometry.label_elongation`). The rules that
  ask whether a piece of skeleton lies inside a vessel divide lengths along z by it, and so do
  the junction regions (E049). Vessel radii are measured within a slice, where the blur does not
  inflate them.
- **The refractive index and the tissue's shrinkage,** which make a step along z in the sample
  differ from the stage's step. `Volume.with_axial_correction(factor)` records a factor that
  only the measures apply to distances along z (`Volume.corrected_spacing`,
  `metrics.corrected_spacing`); the segmentation, the skeleton and the graph do not depend on
  it, since the factor is often unknown (E049).

## 4. Presets

A preset is a YAML file with one section per function, whose keys are that function's
arguments: `segmentation` for `local_threshold`, `axial_blur` for `estimate_axial_sigma` (3D),
and an optional `refinement`, a refiner as `Refiner.to_dict` writes it. It also records a
`description`, the `unit` of its physical settings and the number of dimensions (`ndim`).
`presets.load(path, unit=)` checks every section against its function's signature, and
the unit against the data's. `presets.save(path, label, graph, description=)` writes the
settings a run used, read from the label (`metadata["segmentation"]`) and the graph
(`graph.graph["refinement"]`), so a run is recorded in the form it is repeated from.

pyvane ships no presets: the right threshold and sizes depend on the staining, the microscope and
the tissue, and the ones evaluated on synthetic stacks did not carry over reliably to real ones.

## 5. Segmentation

`local_threshold(vol, *, snr_threshold, background_sigma, min_component_size, max_hole_size,
smoothing_sigma_vox=1.0, axial_sigma=None, ...)` makes a boolean Volume:

1. **Contrast** (`local_contrast`): the image smoothed by a Gaussian of `smoothing_sigma_vox`
   voxels (one width, or one per axis; 1 voxel along every axis by default), minus its local background, a Gaussian average of standard deviation
   `background_sigma` along y and x. In 3D the background is taken within each slice, because the
   brightness of a stack often changes with depth.
2. **Axial sharpening** (3D, when `axial_sigma` is given; `sharpen_axially`): an unsharp mask
   along z, c + strength (c - G_z(c)), where G_z is a Gaussian along z of twice
   `axial_sigma` (strength 2; E027). It removes most of the blur above
   and below vessels. `estimate_axial_sigma` measures the blur on the stack as acquired, from the
   z profiles through bright points on the thinnest vessels (E047).
3. **Threshold:** the contrast above `snr_threshold` times its noise level, the robust standard
   deviation of the contrast (`noise_level`, 1.4826 times the median absolute deviation). With
   the sharpening, the contrast before sharpening must also be above `signal_floor` (1) noise
   levels, so that the sharpening alone cannot label the background beyond the tissue (E052).
4. **Cleanup:** pieces smaller than `min_component_size` are removed and holes up to
   `max_hole_size` filled, whether or not they touch a side of the image (0 fills none).

The settings used are written to the label's `metadata["segmentation"]`.

### Label regularization

`regularize_label(label)` makes a 2D label stable: a vessel segmented again with slightly
different voxels should give the same skeleton graph. A thresholded label has a ragged outline,
which thinning turns into spurs, and where two vessels run side by side and barely touch, a
ladder: a row of small holes separated by thin rungs, which thins into many short edges and
junctions. Regularization changes only voxels at the scale of the vessel's width, in four
steps (`pyvane.segmentation.regularization` defines every term):

1. **Ladder cuts.** A thin hole is a region of background enclosed by the label and at most two
   voxels wide. Where two thin holes touch only at a corner, the label voxel between them nearer
   the background is cut, so the holes become one slit; the same is done where such a slit
   touches other background at a corner. A ladder whose cuts would split a piece of the label
   (two vessels joined only by the ladder) is left uncut.
2. **One median** of 3x3 voxels, which may not fill the cuts or the slits.
3. **Cluster guard.** Each group of voxels the median changed (a cluster) is applied alone to
   the label and measured by four lengths along paths inside the label: how much it shortens a
   path (a merge), lengthens one (a break), how deep the voxels it removes reach (a deleted
   branch), and how long a hole it closes or opens. A cluster any of whose lengths exceeds the
   local vessel width (twice the largest distance to the background over it, before or after
   the change), capped at twice the label's mean vessel width (its area over its skeleton's
   length), goes back. A cap is needed because a fill between two vessels side by side is
   measured in the region it creates, about as wide as both vessels together. A cluster that
   would leave a piece of added voxels alone at the image side goes back too.
4. **Diagonal fill.** A one-voxel hole with background at a corner, a notch pinched off rather
   than a hole of the vessel, is filled; other one-voxel holes are kept as real small loops.

The label's pieces are never joined or split; a short piece may be deleted whole. On 2,789 real
2D projections of mouse cortex (label review, 2026-12-16), the guard reverted 2.2% of the
median's clusters, the raw skeleton graphs had 24% fewer junctions, the skeleton of a projection
rotated by 45 degrees disagreed with the unrotated one at 3.6% of its voxels instead of 6.8%, and
a second regularization changed 0.5% of the label's voxels. The
refinement's defaults were evaluated on labels without regularization.

Regularization in 3D is not defined yet. The definitions carry over (26-connected label,
6-connected background, a 3x3x3 median), but a background region enclosed by a 3D label is a
cavity, not a loop of the vessels, and `fill_holes` fills the small ones. The loops of a 3D
label are tunnels, open to the background outside, which the ladder cuts and the hole length do
not see.

## 6. Skeleton and raw graph

`skeletonize(label, method)` offers Lee's thinning (`"lee"`, the default, with the end points
preserved), scikit-image's implementation of it (`"skimage"`), a salient skeleton
(`"multiscale"`) and Palágyi and Kuba's parallel thinning (`"palagyi_kuba"`).

`graph.build(skeleton)` turns the skeleton into a networkx `MultiGraph`: every branch becomes an
edge, and each cluster of voxels where branches meet becomes one node, placed on the cluster's
voxel nearest the cluster's mean and joined to its edges by the shortest paths through the
cluster. Nodes left with two edges are merged. The graph's conventions, which every step keeps:

- A node has `center` (a voxel) and `skeleton_voxels` (the skeleton voxels it replaces).
- An edge has `skeleton_path`, the voxels between the two centers, ordered from the node with
  the smaller index, and `skeleton_length_vox`, the length of the line from one center along
  the path to the other (`graph.paths.arc_length`). Steps add edges with
  `graph.edit.add_path_edge`, which keeps both conventions.
- `graph.graph` records `ndim`, `spacing`, `unit`, `axial_correction` and `image_shape`; the
  refinement adds `refinement` (the refiner as plain data) and `elongation`, and `extract` adds
  `regularized` and `skeleton_method`.
- The refinement ends by adding to every edge `smoothed_path`, its centerline from center to
  center smoothed along the path, and `junction_trim`, the numbers of its path voxels inside the
  junction regions at its two ends (`refinement.add_edge_geometry`, which does the same for a
  graph that was not refined). Nothing after the refinement changes the graph's nodes or paths.

Every length along a path is computed by one function, `graph.paths.step_lengths`, with the
voxel size or a z scale as the scale of each axis: `path_length` adds the steps in order,
`cumulative_lengths` gives the position of each point along the path and `arc_length` adds the
node centers. `graph.validate.check_graph` lists the violations of the conventions, including
voxels outside the label on edges that are not bridges (on bridges too, against the label with
the added voxels, when these are given), and two edges that share voxels or run
in neighbouring voxels outside the junctions of their nodes (`find_touching_edges`). A junction
there is the junction region of its node or the cluster of skeleton voxels the node stands for
(`skeleton_voxels`), which a node made by `CollapseJunctions`, `MergeJunctionClusters` or
`SplitCrossings` extends with the nodes and paths it replaces.

## 7. Refinement

### Steps, context and refiner

A step is any object with a `name`, the dimensions it supports (`supported_ndims`), a
`prepare(graph, context)` method that builds what the step alone needs, and a call
`step(graph, context)` that changes the graph in place and returns its decisions (an empty
list when it changed nothing). The `Step` protocol is public, so a heuristic can be tried
without changing pyvane.

The `Context` is shared by the steps of one run. It holds the label, its spacing, the optional
image contrast, and maps that several steps need, computed the first time they are used: the
distance of each label voxel to the background and the vessel radius map (the distance to the
background within each slice in 3D, `label_geometry.vessel_radius_map`). It measures the label's
elongation once, before the first pass, and gives `z_scale`, the length a step along z counts in
the rules on whether a piece of skeleton lies inside a vessel: one over the elongation (at most
one voxel), or one voxel with `Refiner(z_length_scaling="none")`.

A `Refiner` holds two lists. `repeated_steps` run in order and repeat until a whole pass leaves
the graph unchanged (at most `max_passes`), because one step can create work for another;
`final_steps` then run once. `Refiner.run(graph, label, contrast=None)` refines a copy of the
graph after checking every step's dimension and the label's voxels, first removing the nodes with
no edge (skeleton pieces of a few voxels with no branch, recorded as `remove_isolated_node`
decisions of step `"Refiner"`). In 2D it also marks the tips of the vessels leaving the image
with the node attribute `border` (`border._mark_border`: the leaves that own a crossing of the
sides, a stretch of label voxels along them given to the edge holding most of it), before the
first pass, so that `PruneBulges` does not judge them, and again after the passes, for the leaves
that came to own a crossing through a merge; a mark is never removed during the run. It
returns a `RefineResult`
with the graph, the decisions, the number of passes and the skeleton paths of the edges it
removed (without their parts inside junction regions), which the visual checks draw. Variants
are made without patching: `replace(step)`, `without(StepClass)`, `insert(step, before=name)`
and `add_final(*steps)`. `to_dict` and `from_dict` turn a refiner into plain data and back.

A `Decision` records `step`, `action`, the `nodes` involved, a `location` (a center, or the
removed path), and for the deciding actions the `value` the step measured and the `threshold`
it compared it with, so the margin shows which decisions a small change of the setting would
flip, and the label voxels it found spurious (`removed_voxels`, `PruneBulges`) or the background
voxels it adds (`added_voxels`, the 2D `BridgeGaps`). The actions are `remove_leaf`, `merge_junctions`, `move_leaf_tip`, `join_tips`,
`split_crossing` and `cut_z_bridge`; the changes that follow from them have their own actions
without a value (`merge_degree_two`, `merge_edge`, `move_edge`, `remove_edge`).

### The steps

| step | setting (3D / 2D default) | dimensions | what it does |
|---|---|---|---|
| `MergeDegreeTwo` | none | 2D, 3D | merges the two edges of every node of degree two |
| `PruneBulges` | `min_salient_height` (1 typical radius, main setting), `min_bulge_voxels` (6), `min_bulge_size` (1.5) | 2D | judges a leaf branch by its bulge, the part of its label region beyond a wall at its mouth: the segment between the two corners where the outline of its part of the label leaves the other branches' parts, or with one corner a wall through the corner across the leaf. The bulge's depth (inside the bulge, from the wall) decides, in three bands: a bulge of fewer than `min_bulge_voxels` voxels is removed (with the default, it is at most 5.74 voxels deep); a bulge at least `min_salient_height` times the image's typical vessel radius deep is kept; the bulges in between are borderline and removed when blunt, that is when the depth is less than `min_bulge_size` / 2 times the mean width (area / depth, both counted from the wall's voxel centers), written in the code as bulge size 2 (depth − ½)² / area below `min_bulge_size`. With no free surface the leaf is always removed (a stub). A leaf that owns a crossing of the image's sides when the run starts is a vessel leaving the image and is not judged (its tip is marked by the refiner, `border=True`). The bulge of a removed leaf is recorded in `removed_voxels`; the label is not changed. Details in [prune_bulges.md](prune_bulges.md) |
| `PruneSpurs` | `min_reach` (2.0 / 2.5 radii) | 2D, 3D | removes a leaf branch that reaches less than `min_reach` radii out of its parent vessel within the plane; in 3D, keeps a leaf whose tip matches a tip of the graph of the label's projection along z |
| `CollapseJunctions` | `max_bridge_length` (1.0) | 3D | merges two junctions joined by an edge shorter than the setting times the sum of their radii; the node is marked `merged=True` |
| `MergeJunctionClusters` | `max_link_length` (1 + sqrt 2 voxels) | 2D | merges each cluster of junctions joined by edges no longer than the setting, from node center to node center, into one node marked `merged=True`; junctions made by a merge are not linked again |
| `PlaceLeafTips` | none | 3D | cuts the part of a leaf's end that climbs off the vessel's axis along z and moves the tip to the matching tip of the projection's graph; a leaf left with nothing outside its parent's junction region is removed (a spur along z) |
| `MarkBorder` | none | 3D | marks the leaf tips whose label reaches a side of the image and whose end does not point away from it (`border=True`); it moves no tip and changes no path. In 2D the refiner marks the tips itself (see above), so the step is not listed |
| `BridgeGaps` | 2D: `max_gap` (2 typical radii R), `max_angle` (45 degrees), `min_elongation` (2), `both_elongated` (True); 3D: `max_gap` (6 tip radii) | 2D, 3D | joins two leaf tips facing each other across a gap with a straight edge, merged with the two leaves into one edge marked `bridge=True`. In 2D: the gap (the segment's length outside the two leaves' label-map regions) is at most `max_gap` R; in the tube of radius R around the segment, each leaf's region counts only in the piece that holds its tip, another piece of it reaching between the tips (a leaf bending back across the gap) being in the way, and no other label lies on the segment or in the tube except the edges at the parent node of one of the leaves; the worst of the two tips' angles to the segment (directions over the last 2 R of the path) is at most `max_angle` × (1 − gap / `max_gap`); both leaves (one if not `both_elongated`) have length² / area at least `min_elongation` (for a leaf at a junction, its bulge as `PruneBulges` cuts it, length = depth − ½; for an edge with no junction, its region, length = the depths of its two halves from where they meet); pairs taken by gap, each tip once; the background voxels within min(R, r1, r2) of the segment go to `added_voxels`, and `bridge_runs` finds the bridges along the merged paths. In 3D (the earlier rule, kept until 3D is reviewed): gap at most `max_gap` radii of the larger tip, each tip within 45 degrees; a bridge that passes another edge is marked `crossing=True` |
| `SplitCrossings` | `max_bend` (45 degrees) | 2D | splits a junction where two vessels cross in the image into two edges marked `crossing=True` |
| `CutDippedZBridges` | `min_dip` (0.5) | 3D | cuts an edge running mostly along z along which the image contrast dips, the blur between two vessels stacked in z; needs the contrast |

The defaults (`refinement.default(ndim)`):

- 3D: `MergeDegreeTwo`, `PruneSpurs(2.0)`, `CollapseJunctions(1.0)` repeated; then
  `PlaceLeafTips`, `MarkBorder`, `BridgeGaps(6.0)`.
- 2D: `MergeDegreeTwo`, `PruneBulges()` repeated; then `BridgeGaps()`.
  `PruneSpurs(2.5)`, the 2D default before, remains available.

`RemoveContacts` and `MergeHoleLoops` were removed (2026-12): on real 2D projections the contacts
they removed were mostly real vessel segments, and the loops they merged or deleted were often
real; the holes in the label are left to the label regularization (in 3D, still to be
done). In 2D, `CollapseJunctions` was replaced by `MergeJunctionClusters`, which is an option:
the junction radius it used is too noisy at the scale of a junction, and the short edges between
junctions are as often crossings, touching vessels or close real junctions as junctions split
by the thinning. Its link length of 1 + sqrt 2 voxels keeps the clusters almost always pairs;
longer links make clusters of three or more junctions steadily more common, with no length at
which they suddenly appear. The evidence below was measured with the earlier defaults.

Evidence: the spur reach (E033), lengths along z divided by the elongation with a junction
reach of 1.0 in 3D (E049), a junction reach of 0.75 in 2D, which keeps merged nodes at the branch
points (E057), the removal of the leaves `PlaceLeafTips` cuts to nothing (E058), the gap
bridging in both dimensions (E045, E052), the review of every
default on 18 real stacks (E052). `SplitCrossings` (E042, E052) and `CutDippedZBridges` (E030,
E051) are options: each helps on some data and makes wrong cuts on other data.

### Geometry shared by the steps

- **Radii** are read from the vessel radius map, so every setting in radii works at any voxel
  size.
- **Junction regions** (`label_geometry.inside_junction`, `junction_radius`, `junction_trims`):
  the points closer to a junction's center than its in-plane radius, with distances along z
  divided by the label's elongation. The part of a path inside the regions at
  its ends is counted from each end up to the first point outside (the trims). The removed paths
  of the 3D steps, the edge measures and the label map use this one definition (E055); the
  removed paths of `PruneBulges` end at the leaf's mouth instead.
- **Directions of branch ends** are taken over a length measured along the path, in radii
  (`graph.paths.index_back_along`; E056).
- **Paths stay in the label.** Clusters, merged junctions and split crossings are joined
  through label voxels (`graph.paths.shortest_voxel_path`). `BridgeGaps` alone leaves the label,
  and the `bridge` and `crossing` marks are kept when edges are merged
  (`graph.edit.edge_flags`). In 2D its path lies in the label with the added voxels
  (`added_voxels`), and `bridge_runs` finds the runs of a merged path in them.

## 8. Measures

`measure_edges(graph, label)` adds the measures of every edge, in the unit of the spacing with
the axial correction applied, and changes nothing else in the graph:

- Lengths are measured on `smoothed_path`, since a path of voxels is a staircase whose length is
  7 to 11% too long (E036; in 2D, E044). The path runs from node center to node center, so a
  leaf ends where the skeleton ends, about one radius before the end of the vessel in the label.
  Earlier versions continued leaf ends straight to the label's surface; the direction of a
  skeleton's end is unstable (an end often forks toward the corners of a blunt vessel end), and
  the continued path no longer ended at the node, so the continuation was removed (2026-12-17).
  A graph without `smoothed_path` is measured on smoothed paths computed on the fly and not
  stored.
- The radius at each point is the distance to the background within its slice. It is measured
  only outside the junction regions at the edge's ends, as the refinement's trims give them
  (`junction_trim`, the path voxels inside, which the label map also gives to the junctions;
  `radii` is NaN there, and each point of the smoothed path, where `mean_radius`, `min_radius`,
  `max_radius` and `length_outside_junctions` are measured, counts as inside or outside with its
  nearest path voxel, so that all agree on which edges have a radius): an edge lying entirely
  inside them, as short edges between close junctions do (28% of the edges of real 2D
  projections), gets no radius, since the label there is a junction's, about 1.3 times wider than
  the vessels outside (outputs/junction_disks, 2026-12-25). Each node gets the `radius` of its
  junction region.
- `tortuosity` is the edge's length divided by the distance between its ends.
- A 2D graph is measured through a 3D graph of one slice.

`pyvane.metrics.network` gives `image_size`, `total_length`, `length_density`, `branch_points`,
`branch_point_density`, `mean_radius` (weighted by the edges' lengths outside the junction
regions, where their radius is measured) and `mean_tortuosity` (weighted by length), and
`summary` with all of them and the unit. Each takes a region of interest (`roi=`): a segment of
a smoothed path counts when its end lies in the region, a branch point when its center does, and
densities are per volume (or area) of the region; `measure_rois` measures each region of an
image of regions. Edges marked `crossing=True` pass another edge without a node, so a crossing
counts no branch point.

`line_fit_tortuosity(graph, scale)` is a local measure of bending: at each point of a smoothed
path, the mean distance of the points within `scale` / 2 to a straight line fitted to them,
averaged along each edge and over the edges longer than `scale` / sqrt(2) (NaN when none is).
The paths are resampled one in-plane voxel apart in physical units first.

`graph.map_label_to_centerline(graph, label, junctions=False)` gives every label voxel the id of
a centerline voxel it is reached from without going deeper into the label (a watershed of the
distance to the background from the centerlines, the image's outside counting as background); with
`junctions`, the voxels of the junction regions go to the junction. `centerline_map_to_edges`
groups the ids by edge, and `attribute_image` paints an edge or node attribute on the label; the
voxels of an element without a value (NaN, such as the radius of an edge inside its junctions) get
`invalid_value`, NaN like the background by default. `local_radius_image` draws the label by its
local radius, each voxel holding the vessel radius at its centerline voxel, junctions included
(a picture of the label, not a measure).

## 9. The pipeline

`extract(label, spacing=None, *, regularize=None, skeleton_method="lee", refiner=None,
measure_edges=True, contrast=None)` regularizes a 2D label (`regularize=None` does so in 2D and
not in 3D; `False` skips it), skeletonizes the label, builds the raw graph, refines it with the
given refiner or the default of the label's dimension, and measures its edges. It returns an
`Extraction` with the label used (regularized or as given), the skeleton, the raw graph, the
refined graph, the decisions and the removed paths. The graph records everything needed to
repeat the run: the spacing and unit, the axial correction, whether the label was regularized,
the refiner and the skeletonization method. A typical 3D run:

```python
import pyvane as pv

vol = pv.io.read_czi("stack.czi", channel="488")
sigma = pv.segmentation.estimate_axial_sigma(vol, background_sigma=20)
label = pv.segmentation.local_threshold(pv.resample_z(vol), snr_threshold=2.5, background_sigma=20,
                                        min_component_size=400, max_hole_size=400,
                                        axial_sigma=sigma)
result = pv.extract(label)
pv.metrics.summary(result.graph)
```
