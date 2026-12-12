# pyvane's interface: a design proposal

> **Note (2026-12-11).** pyvane was reorganized after this design: one subpackage per stage
> (`io`, `segmentation`, `skeletonization`, `graph`, `refinement`, `metrics`), one function per
> job, and the segmentation separate from `extract`, which now starts from the label and
> returns an `Extraction` (skeleton, graphs, decisions). The module and class names below
> (`pyvane.refine`, `pyvane.segment`, `LocalThreshold`, `Network`, `Config`, ...) are those of
> the code before it, kept at the git tag `pre-reorganization`. The decisions and their
> evidence still hold, except that the segmentation's settings no longer have defaults: they
> come from presets (`pyvane.presets`, 2026-12-12), and every physical quantity is in the unit of
> the spacing. Many settings and attributes were also renamed then (for example `k` is
> `snr_threshold`, `PruneSpurs(reach)` is `PruneSpurs(min_reach)`, the edge `points` are
> `smoothed_path`).

Draft 2 for review, 2026-12-08; the user's answers to section 9 are recorded there (same day).
Implemented on the branch interface-v3 (not merged): migration steps 1-4 (section 7), except
`CutDippedZBridges`.

Draft 1 (2026-12-06) had defaults for 3D stacks only. Draft 2 adds the 2D column, from vasynth's
2D evaluation (logs E037-E044) and the decisions the user took on 2026-12-08. The interface is
one interface for 2D and 3D data: the same classes and calls, with defaults per dimension.

## 1. Why this document

The evaluations in vasynth settled what pyvane's pipeline should do by default.

**3D stacks** (logs E025-E036):
- **Segmentation:** the local threshold, with an optional axial sharpening. The sharpening
  lowers the blur above and below each vessel. It has two knobs, alpha 2 and blur x2, and the
  threshold is chosen in noise units. All three have defaults that the user can change.
- **Skeleton:** Lee's thinning, as now.
- **Refinement:**
  - pyvane's refine with `spur_reach` 2 instead of 2.5;
  - gap bridging at 10 um after the refinement;
  - the step order unchanged.
- **Documented options, not defaults:**
  - R1, which cuts Z bridges whose contrast dips (dip 0.5);
  - `junction_reach` 1.
- **Measures:** `measure_edges` defaults to the "smoothed" estimator.

**2D images** (logs E037-E044, on maximum projections of the benchmark's stacks and on the 100
real VessMAP crops; decisions of 2026-12-08):
- **Segmentation:** the same local threshold as in 3D, in the plane. Other backgrounds and
  threshold units were tested and are not adopted.
- **Skeleton:** Lee's thinning.
- **Refinement:**
  - pyvane's refine with today's 2D knobs (`spur_reach` 2.5);
  - the step order unchanged (E044: no order moves a class by more than 2 junctions);
  - **gap bridging after the refinement: an option, off by default** (E042: fewer breaks and
    spurs on synthetic images, little change on real crops);
  - **crossing detection: an option, off by default**, for branch-point counts on clean
    images (E042: a projection draws two vessels at different depths crossing as a junction;
    the detector splits about 85% correctly on clean labels, but finds only 15-30% of
    crossings and costs a few junctions on noisy ones).
- **Measures:** the "smoothed" estimator, which is accurate in 2D (E044: length within 1-2.4%
  on drawn shapes; radius within 2.5% on rings and inclined bands, 11-32% large on bands along
  the pixel axes or diagonals).

Adding these to the current functions would add more flags to `create_graph`, and some of them
need inputs that it does not take today, such as the image and the voxel size. This document
proposes an interface that keeps every heuristic a separate, named piece with one knob. It
lists what it would change, how to migrate, and the open questions (section 9).

## 2. Problems with the current interface

All of these showed up while evaluating pyvane from vasynth.

1. **A heuristic cannot be changed without patching private code.**
   - vasynth replaced `pyvane.graph.guided._xy_reach` with `mock.patch` to test two leaf
     rules: leaf support and face leaves (E028).
   - It turned steps off by patching their functions (the ablations of E026 and E041).
   - It copied the whole loop of `refine_graph` to try other step orders
     (`vasynth/eval/step_order.py`, E035, E044).
2. **New heuristics have no place inside pyvane.**
   - `create_graph(skel_img, bin_img, ...)` takes neither the image nor the voxel size.
   - R1 reads the image contrast, gap bridging works in um or in vessel radii and reads the
     contrast, crossing detection reads the label's widths, and the sharpening works on the
     image, so all of them live in vasynth.
3. **Hidden couplings.**
   - The projection guide is built with `spur_reach` (`prune_ratio_2d=spur_reach`).
   - `spur_reach=0` turns off the leaf rule, the guide and, with it, the tip placement.
   - The label's elongation is computed only when `tunnel_width > 0`.
   - A knob set to 0 doubles as an off switch, so reading a call does not tell which steps
     ran.
4. **The voxel size is handled differently from function to function.**
   - `create_graph` says "an isotropic image is assumed".
   - The measures take `pix_size`.
   - `vessel_segmentation` returns an ndarray or an `Image` depending on its input.
   - Even a label resampled to equal slice spacing is anisotropic in um once the optical Z
     scale is applied (refractive index): Z is 1.37-1.40 times XY on the benchmark's grids.
   - The "voxel" radius, which uses the mean voxel size, is 16-19% low because of this (E036).
5. **The segmentation threshold is in raw intensity units.** It does not carry over from one
   image to another. vasynth thresholds the contrast in units of its noise level (k), which
   carries over better.
6. **2D support is partial and implicit.**
   - The "smoothed" estimator works only in 3D (`smoothed.measure_edges` reshapes paths to 3
     columns). vasynth measured 2D graphs by lifting them to a one-slice 3D graph.
   - The leaf-tip placement, the projection guide and the label's elongation are 3D only.
     `refine_graph` skips them through `is_2d` checks inside the code, so a 2D call silently
     runs a different refinement.
   - The segmentation's options differ by dimension without saying so: `hole_size` exists only
     in 2D, and the 3D path fills every enclosed background region.
7. **Decisions are not visible.** `step_callback` reports which step changed the graph, not
   what each step removed or merged, or how close it was to its threshold.

## 3. Principles for the new interface

- **One interface for 2D and 3D.** The same classes and calls take a 2D image or a 3D stack.
  Code written for one runs on the other wherever the methods have a meaning for both.
- **Dimensions are explicit.** Every stage and step states whether it works in 2D, 3D or
  both. A step that has no meaning for the data's dimension raises an error instead of being
  skipped silently.
- **Defaults per dimension, each backed by an evaluation.** `default(ndim=2)` and
  `default(ndim=3)` are written out in full; a default changes only where an evaluation
  supports it, in that dimension.
- **One step, one knob.** Each heuristic trades precision for recall through one knob, whose
  direction is documented ("higher: fewer spurs, more short real branches lost").
- **Off means absent.** To turn a step off, the user leaves it out of the list. No knob value
  means "off".
- **Explicit order.** The order of the steps is the order of the list.
- **Voxel size travels with the data.** It is never assumed.
- **Decisions are recorded.** Every removal, merge, join or split is logged with the value the
  step measured and the threshold it compared it with.
- **The core stays functional.** The current tested functions remain the implementation; the
  new objects are a thin layer over them.
- **Small surface.** About a dozen step classes, a `Protocol` rather than a class hierarchy,
  and no plugin registry.

## 4. Approaches considered

| approach | idea | verdict |
|---|---|---|
| A. functions + parameter objects | keep the functions; group knobs into dataclasses per stage | fixes the long signatures only; order, swapping a rule and per-decision output still need patching |
| B. steps as objects (composition) | each heuristic an object with one knob; a refiner runs an ordered list until the graph stops changing | **proposed** for refinement and segmentation |
| C. pipeline class | one object holding all stages, `run(volume)` returns every intermediate | **proposed as a thin top layer only**; used alone it becomes one large object with many options |
| D. config strings or dicts | `"refine:spur_reach=2,gap=10"` as in vasynth | **proposed only as serialization** (`to_dict` / `from_dict`), for sweeps and reproducibility |
| separate 2D and 3D modules | `pv.d2.*` and `pv.d3.*` with their own classes | rejected: most methods are the same in both dimensions, and two copies would drift apart |
| callbacks or hooks | extend `step_callback` | observes a run, cannot change it; kept for progress reporting |
| inheritance hierarchy | subclasses override parts of a base refiner | hides behaviour; rejected |

## 5. Proposed design

### 5.1 Volume: the data and its voxel size

```python
vol = pv.Volume(img, spacing=(dz, dy, dx))          # um, a 3D stack
vol = pv.Volume(img2d, spacing=(dy, dx))            # um, a 2D image (a plane or a projection)
vol.data, vol.spacing, vol.ndim, vol.shape
```

- It replaces `pyvane.util.image.Image`, which is removed (9f).
- `pv.io.read_czi(path, channel=...)` returns a Volume with the spacing and the optics read
  from the file (numerical aperture, emission wavelength, acquisition mode), kept in
  `vol.meta`.
- Every stage takes a Volume, or a plain array plus `spacing=`. A plain array without a
  spacing means unit spacing, with a warning in 3D (in 2D square pixels are the common case,
  so no warning).
- Labels, skeletons and graphs carry the spacing too: a label is a Volume of bools, and a
  graph stores `graph.graph["spacing"]` and `graph.graph["ndim"]`. Node centers and edge paths
  have `ndim` coordinates, as today.
- **Resampling is a separate function, before the segmentation** (9c):
  `pv.resample(vol, spacing=None)` interpolates the image along Z to the XY spacing (or to a
  given spacing), so the label, which is kept and reused, is made on an isotropic grid with no
  information thrown away. The segmentation itself never resamples.
- A 2D image is not promoted to a one-slice 3D stack, because several steps behave
  differently on the two (section 5.7). Where an implementation is 3D only today (the
  "smoothed" estimator), the lift to one slice is an internal detail of that function.

### 5.2 Segmentation

```python
segmenter = seg.LocalThreshold(
    k=...,                        # threshold on the contrast, in units of its noise level; default per dimension (9a)
    smoothing_um=1.0,             # Gaussian pre-smoothing (now `sigma`); in-plane in 2D
    background_radius_px=40,      # the local average window (now `radius`)
    min_component=...,            # smallest component kept, in um3 (3D) or um2 (2D) (9l)
    max_hole=...,                 # enclosed background regions up to this size are filled (9l)
    sharpening=seg.AxialSharpening(alpha=2.0, blur_scale=2.0,
                                   axial_sigma_um=pv.optics.estimate_axial_sigma(vol)),  # 3D only, or None
)
label = segmenter.apply(vol)      # a boolean Volume
segmenter.last_info               # noise level, threshold, and the contrast (read by image-based steps)
```

- **Contrast:**
  - the pre-smoothed image minus its local average (a Gaussian of sigma radius / 2 pixels); in
    3D per slice, in 2D on the image, as now;
  - with `sharpening` (3D), an unsharp mask along Z: c + alpha (c - G_z(c)), where G_z is a
    Gaussian along Z with the objective's axial sigma times `blur_scale` (E027);
  - the noise level is the robust standard deviation of the contrast (1.4826 x the median
    absolute deviation), measured after sharpening.
- **Threshold:** contrast > k x noise; with the sharpening, also the contrast before sharpening
  above `AxialSharpening.signal_floor` (1) of its own noise level (E052: beyond the tissue the
  sharpening alone labels background). For old scripts, `threshold_abs=` keeps the raw-unit
  threshold.
- **Then:** small components are removed and enclosed background up to `max_hole` is filled.
  Both options exist in both dimensions (today `hole_size` is 2D only and 3D fills every hole).
- **The sharpening is a separate object.** The segmenter works without it, and other
  sharpenings, such as a Wiener filter (E031), could be added with the same interface.
  `AxialSharpening` has no 2D meaning and raises on a 2D Volume.
- **The axial sigma** (9b) is given in um, or estimated from the stack by
  `pv.optics.estimate_axial_sigma` (9b2). An earlier plan computed it from the parameters in the
  image file (numerical aperture, emission wavelength, refractive index 1.4).
  Correction (2026-12-08, step 2): an earlier draft said that one empirical factor (1.84) turns
  the widefield formula into the blur fitted on real stacks. That compared stale numbers. The
  values the sharpening was evaluated with (stage um: 10x 2.93, 20x 0.59, confocal 4.67) are
  1.58, 1.08 and 1.10 times the widefield formula's (FWHM = 0.88 lambda / (n - sqrt(n^2 -
  NA^2)), as a Gaussian sigma, divided by n). And the real 10x blur measured on real stacks is
  about 1.4 times the simulated one (E027), so about 2.2 times the formula; at 20x the real and
  simulated profiles agree with the formula. The formula alone under-sharpens 10x stacks
  (E027: a sigma too small loses the gain, one too large up to x2 is safe). How the helper
  should handle this is open (question 9b2).
- **The contrast is kept** in `last_info`, and `extract` passes it to the refinement for the
  steps that read it (R1 in 3D).
- **Not adopted (E042-E044, user 2026-12-08):** other backgrounds (a median or percentile
  over a disk, a tube filter), other threshold units (a percentile of the contrast), label
  smoothing. They gained on synthetic projections but only tied the recipe on real images.

### 5.3 Skeleton and raw graph

- **Unchanged:** `pv.skeletonize(label, method="lee")`, in 2D and 3D.
- **Building the raw graph:** `pv.graph.build(skeleton)` does what `create_graph` does before
  refining: it builds the graph from the skeleton and collapses the voxel clusters at junctions
  into single nodes (`graph_from_skeleton`, `remove_clusters`). It has no knobs.

### 5.4 Refinement: steps, context, decisions

**A step:**

```python
class Step(Protocol):
    name: str
    ndims: tuple[int, ...]                                                 # (2,), (3,) or (2, 3)
    def prepare(self, ctx: Context) -> None: ...                          # builds what it alone needs
    def __call__(self, graph: nx.MultiGraph, ctx: Context) -> list[Decision]: ...  # [] = no change
```

**The context:**
- It is shared by the steps of one run and holds the label, the spacing, `ndim`, the optional
  image contrast (for R1 in 3D), and lazily computed
  maps: the distance transform of the background and the in-plane radius map.
- A step builds its own extras in `prepare`: `PruneSpurs` builds the projection guide with its
  own reach (3D). An unused step costs nothing.
- The context measures the label's elongation once, before the first pass (3D: how many times
  taller than wide the label is at the skeleton, `label_geometry.label_elongation`).
- **How z enters a length (step 5, vasynth E049).** Every rule but the angles compares a length
  with a local in-plane vessel radius (the in-plane distance to the background). An axially
  blurred vessel is taller than wide, so a piece of skeleton running along z can stay inside one
  vessel's body over a length of several radii. The rules that ask whether a piece stays inside
  a body (`RemoveContacts`' exposed length, `CollapseJunctions`' bridge length, `MergeTunnels`'
  path distance) divide its z extent by the label's elongation (`Refiner(z_lengths=
  "elongation")`, the default; `Context.z_scale`). `PlaceLeafTips`, which asks whether a tip
  lies on the vessel axis, counts the z step at its size in pixels (`Context.z_step_pixels`).
  `create_graph` keeps z in pixels (`z_lengths="pixels"`), so it returns the same graphs.

**A decision:**

```python
@dataclass(frozen=True)
class Decision:
    step: str            # "PruneSpurs"
    action: str          # "remove_leaf", "merge_junctions", "join_tips", "split_crossing", ...
    nodes: tuple         # node ids involved (before the change)
    where: np.ndarray    # coordinates, ndim columns (a center, or the removed path)
    value: float         # what the step measured (e.g. the leaf's reach in radii)
    threshold: float     # what it compared it with (the knob, in the same units)
```

The margin `value - threshold` shows how close each decision was, so a user can see which
decisions a small change of the knob would flip. vasynth can score each decision directly.

As implemented (step 3), the wrapped functions report what they measured through an optional
`report` list, without changing their result: the leaf's reach in parent radii, the contact's
smallest radius over the smaller junction radius, the bridge's length over the sum of the
junction radii, the largest distance between a tunnel's two paths in label widths. Changes made
as a consequence of a decision have their own action and no value: "merge_degree_two" and
"merge_edge" (the node a removed leaf leaves with two edges), "move_edge" (the edges of a
merged junction moved onto the kept one). Checked on 32 2D window labels and 9 3D stacks
(about 34,000 decisions): every value lies on the removing side of its threshold.

**The refiner:**

```python
refiner = ref.Refiner(
    steps=[ref.MergeDegreeTwo(), ref.RemoveContacts(), ref.PruneSpurs(reach=2.0),
           ref.CollapseJunctions(reach=1.0), ref.MergeTunnels(width=3.0)],
    then=[ref.PlaceLeafTips(), ref.MarkBorder(), ref.BridgeGaps(max_gap=6.0)],
    max_passes=50,
)
result = refiner.run(raw_graph, label, contrast=...)   # result.graph, .decisions, .passes
```

- **Passes:** `steps` repeat in order until a whole pass changes nothing, as in `refine_graph`
  today (2-5 passes on the benchmark, E035). `then` runs once, in order.
- **Dimension check:** before the first pass, `run` checks every step's `ndims` against the
  data and raises on a mismatch.
- **The defaults:** `ref.default(ndim=3)` and `ref.default(ndim=2)` (below).
- **Variations without patching:**

  ```python
  ref.default(ndim=3).replace(ref.PruneSpurs(reach=3))
  ref.default(ndim=3).without(ref.MergeTunnels)
  ref.default(ndim=3).insert(ref.CutDippedZBridges(dip=0.5), before="RemoveContacts")
  ref.default(ndim=2).insert(ref.SplitCrossings(), before="BridgeGaps")   # the 2D option
  ```

**Built-in steps:**

| step | wraps | knob (default) | higher knob means | 3D | 2D |
|---|---|---|---|---|---|
| `MergeDegreeTwo` | `remove_degree_two_nodes` | none | | default | default |
| `RemoveContacts` | `remove_false_anastomoses` | none (two fixed ratios, 0.7 and 1.0) | | default | default |
| `PruneSpurs` | `guided.prune_leaves`, with the projection guide in 3D | `reach`, in radii (3D 2.0, 2D 2.5) | fewer spurs, more short real branches lost | default | default (the reach rule alone) |
| `CollapseJunctions` | `collapse_internal_bridges` | `reach`, in radii (3D 1.0, 2D 1.5) | fewer junctions split in two, more close real junctions merged | default | default |
| `MergeTunnels` | `merge_tunnels` | `width`, in radii (3.0) | fewer label holes, more tight real loops merged | default | default (without the elongation) |
| `PlaceLeafTips` | `guided.place_leaf_tips` | none | | default (then) | raises |
| `MarkBorder` | `border.mark_border` | none | | default (then) | default (then; the image edges) |
| `SplitCrossings` | vasynth `crossings_2d.split_crossings` (E042) | `bend` (45 degrees) | more crossings split, more real junctions split | raises | option (then) |
| `BridgeGaps` | vasynth `bridging.bridge_gaps` (E045) | `max_gap`, in tip radii (6) | more breaks closed, more false joins | default (then) | default (then; E052) |
| `CutDippedZBridges` | `graph.zbridges.dipped_z_bridges` (vasynth R1); needs the image contrast | `dip` (0.5) | fewer cuts | option for dense stacks | raises |

**Defaults per dimension:**
- `ref.default(ndim=3)`: the list above with `PruneSpurs(reach=2.0)` and
  `CollapseJunctions(reach=1.0)` (with z over the elongation, 1.0 keeps the junctions that 1.5
  found with z in pixels, with fewer extra ones; E049), then `PlaceLeafTips`, `MarkBorder`,
  `BridgeGaps(max_gap=6)`.
- `ref.default(ndim=2)`: `MergeDegreeTwo`, `RemoveContacts`, `PruneSpurs(reach=2.5)`,
  `CollapseJunctions(reach=1.5)`, `MergeTunnels(width=3.0)`, then `MarkBorder`,
  `BridgeGaps(max_gap=6)`. The steps are today's 2D refinement written out, for which the 2D
  evaluation found no better knob setting (E042, E044), plus the gap bridging, an option until
  E052 (every bridge checked on real projections joined a visible vessel).
- `extract` and `create_graph` pick the default from the data's dimension.

**`SplitCrossings` (2D option) and `BridgeGaps`** (an option in 2D until E052, now a default):
- **Where they run:** in `then`, after the passes. Crossings are split first, then gaps are
  bridged, as evaluated (E042, "bpost" with crossing splits).
- **`SplitCrossings`** (2D only):
  - It finds a crossing as a node of degree 4 or more, or a few close junctions, whose arms
    pair into two nearly straight lines (each pair's bend under `bend`) of similar widths.
  - It replaces the node by two edges that pass through each other with no node, marked
    `crossing=True`.
  - Its other parameters stay fixed at E042's values: arm span, cluster reach, the width cue.
  - It is meant for branch-point counts on clean images. On noisy labels it splits wrongly
    more often (precision 0.5-0.7), which the docstring says.
  - It has no 3D meaning: in a stack, vessels at different depths do not touch.
- **`BridgeGaps`:**
  - It joins two facing leaf tips by a straight edge.
  - **One rule for both dimensions** (9k, user 2026-12-08; vasynth E045): two facing leaf tips
    are joined when the gap is at most `max_gap` tip radii (default 6), and both tips point at
    each other within 45 degrees, each tip's direction taken over 2 tip radii of its edge.
    - The tip radius is the median of the label's distance transform along the tip's edge.
      All lengths are in um, so the rule means the same on anisotropic 3D grids and in 2D.
    - It needs only the label, not the image.
    - In 3D it matches the evaluated 10 um rule (E034).
    - In 2D it bridges a little more than E042's setting (4 radii with a contrast check): about
      2 more pieces joined per window, with a lower share of bridges on one vessel.
    - E042's contrast check is dropped: it rejected no bridge in 3D and few in 2D.
  - A bridge that crosses another edge passes under it (`crossing=True`).
- **Edges with `crossing=True`** pass over another edge with no node. The measures count
  their length and do not count a branch point there.

Notes on the steps:
- **`RemoveContacts`' two ratios.** They stay fixed, as now. If a user needs them, they become
  that step's parameters, documented as secondary.
- **R1 runs before the graph exists.** It cuts the skeleton. In this design it becomes a step
  on the raw graph: it cuts the raw graph's edges and must be checked for equivalence with the
  skeleton cut. If it cannot match, it stays a function applied to the skeleton. *Done (E051):
  `CutDippedZBridges` removes the edges on the first pass; its candidates and cuts equal
  vasynth's on the 20 dev windows.*
- **New edges keep pyvane's path convention.** An edge's path runs from the node with the
  smaller id to the larger one, and its length is the arc length from center to center. A step
  that adds edges (bridges, crossing splits) must follow it. In vasynth, breaking it corrupted
  the degree-2 merges downstream (E042).

### 5.5 Measures

- `measure_edges(graph, label, method="smoothed")` becomes the default in 2D and 3D (E036,
  E044).
- **In 2D:**
  - "smoothed" is today 3D only. vasynth measured 2D graphs by lifting them to a one-slice 3D
    graph. On drawn shapes of known length and radius this gave length within 1-2.4% and
    radius within 2.5%, except for bands along the pixel axes or diagonals, where the nearest
    background pixel lies 0.2-1 pixel beyond the drawn edge: 11-32% large at radii of 2-3
    pixels (E044; the log first named only the axis-aligned bands, corrected 2026-12-09).
  - Proposal: pyvane's 2D path does the same lift internally first. A native 2D version can
    replace it later and must reproduce it on the same shapes, which become a test.
  - The "voxel" method in 2D: length up to 8% long on inclined vessels (staircase paths).
  - Densities are per area (mm / mm2, branch points / mm2), as now.
- The spacing comes from the graph or the Volume. The "voxel" method stays, documented as
  biased on anisotropic labels.
- The network-level functions (`vessel_density`, `branch_point_density`, `tortuosity`) keep
  their names and read the spacing and the dimension from the graph.
- The docstring states that the radius from a thresholded label is an overestimate whose size
  depends on the modality and on k: +16% to +51% at the benchmark's 3D defaults (E036), +14% to
  +41% with the 2D recipe (E044).

### 5.6 Top layer and results

```python
net = pv.extract(vol)       # 2D or 3D: every stage's default for vol.ndim
net = pv.extract(vol,
                 segmentation=seg.LocalThreshold(k=2.5, sharpening=seg.AxialSharpening(...)),
                 skeleton="lee",
                 refinement=ref.default(ndim=3),
                 measure="smoothed")
net.label, net.skeleton, net.raw_graph, net.graph, net.decisions
net.measures()              # length and branch-point density, radius, tortuosity
net.config.to_dict()        # also stored in net.graph.graph["params"]
pv.extract(vol, **pv.config_from_dict(d))   # rebuild a run from its record
```

- `extract` is a short function, not a stateful object. Users who want to stop after one stage
  call the stages directly.
- As implemented (step 4, `pyvane/pipeline.py`): `extract(vol, spacing=None, *, segmentation,
  resample, skeleton, refinement, measure)`.
  - In 3D, by default it resamples the stack along Z first (`resample=True`) and, when no
    segmentation is given, sharpens with the axial blur estimated from the stack as acquired
    (E046, E047). If the estimate fails (fewer than 20 usable peaks), it warns and leaves the
    sharpening out. The estimated blur is written into `net.config`, so a rebuilt run does
    not estimate again.
  - `Network` holds `volume` (the image segmented, resampled in 3D), `label`, `skeleton`,
    `raw_graph`, `graph`, `decisions` and `config`. `measures()` gives the region size, total
    length, length density (mm / mm3 or mm / mm2), branch points and their density, and the
    length-weighted mean radius and tortuosity, with the spacing taken as um.
  - `Config.to_dict()` is JSON data, stored in `graph.graph["params"]`;
    `config_from_dict(d, steps=None)` returns `extract`'s keyword arguments. Refinement steps
    are rebuilt by name from `refine.STEPS`; a user's own steps are passed in `steps`.
  - `Config.check(ndim)` runs before any stage: sharpening, resampling or a 3D-only step on
    2D data, or an unknown skeleton or measure method, raise.
- It checks that every given stage fits `vol.ndim`, so a 3D configuration passed with a 2D
  image raises at once.

### 5.7 2D and 3D, stage by stage

| stage | 3D | 2D |
|---|---|---|
| `Volume` | `spacing=(dz, dy, dx)` | `spacing=(dy, dx)` |
| `resample` | interpolates Z to the XY spacing, before segmentation | not needed (raises) |
| `LocalThreshold` | contrast per slice in noise units; optional `AxialSharpening` | the same contrast on the image; sharpening raises |
| default k | 2.5 (9a) | 0.2 (9a) |
| small components, holes | `min_component` in um3 (from 500 voxels of the 10x grid); every enclosed hole filled | `min_component` 40 um2; no holes filled (9l) |
| `skeletonize` | lee (default), skimage, multiscale, palagyi_kuba | the same four (each handles 2D today) |
| `graph.build` | as now | as now (2D centers and paths) |
| `Refiner` | `ref.default(ndim=3)`: spur reach 2, leaf tips, border, gap bridging | `ref.default(ndim=2)`: spur reach 2.5, border, gap bridging (one rule for both dimensions, 9k; default since E052); option `SplitCrossings` |
| 3D-only steps | `PlaceLeafTips`, `CutDippedZBridges` | raise |
| 2D-only steps | `SplitCrossings` raises | |
| `measure_edges` | "smoothed" default | "smoothed" default (lifted internally) |
| densities | per volume | per area |

### 5.8 Backward compatibility

- `create_graph(skel_img, bin_img, spur_reach=, junction_reach=, tunnel_width=, keep_rings=,
  full_output=)` stays. It builds the default refiner of the image's dimension with those
  knobs, but without `BridgeGaps`, since it receives no spacing. It returns the same graph as
  today, in 2D and 3D, and an equivalence test checks this.
- `local_threshold.vessel_segmentation(img, threshold, ...)` stays, with its raw-unit
  threshold, as a wrapper.
- Both get a docstring pointing to the new interface.

## 6. What it changes in vasynth

- `pipeline_score.py`'s and `pipeline_score_2d.py`'s refinement specs become config dicts.
- These are removed: the `mock.patch` of `_xy_reach`, the `STEP_FUNCTIONS` ablation table,
  `eval/step_order.py`, and the 2D bridging and crossing code once pyvane has them.
- The per-decision scoring (refine_score, the oracles' removals) reads `result.decisions`
  instead of comparing snapshots.
- vasynth keeps its candidate heuristics as steps of its own (the `Step` protocol is public), so
  testing a new rule needs no change to pyvane.

## 7. Migration order and checks

Each part goes on its own pyvane branch and is merged on the user's OK. Every check runs in
both dimensions.

1. **Refinement.**
   - Add `Volume`, `Context`, `Decision`, the `Step` protocol, the steps that wrap today's
     functions, `Refiner` and both defaults, without `BridgeGaps` and `SplitCrossings`.
   - Check: the result equals `create_graph` (the same node centers and edge paths):
     - on pyvane's tests, including the 2D images;
     - on the 3D dev windows at 3 kq, as in E035;
     - on the 2D dev windows, as in E044 (vasynth's 2D step order already matches
       `create_graph` on 320 of 320 runs).
   - A step of the wrong dimension raises.
   - Then add `BridgeGaps`, `SplitCrossings` and `CutDippedZBridges`, moved from vasynth.
     Check: they equal vasynth's runs (`BridgeGaps` E045's in 2D and 3D, `SplitCrossings`
     E042's, `CutDippedZBridges` E030's), and new edges pass pyvane's `check_graph`.
2. **Segmentation.**
   - `pv.io.read_czi` (with `axial_correction`), `pv.optics.estimate_axial_sigma`, `pv.resample` (9b, 9c).
   - `LocalThreshold` in noise units, and `AxialSharpening`.
   - Check the estimated blur against the simulated one and on real stacks, and the graphs it
     gives (vasynth E047); `pv.resample` against the evaluated orders (vasynth E046).
   - Check: it rebuilds vasynth's sharpened labels exactly on the 3D dev windows, and the 2D
     labels (`make_2d_l2.py`) exactly on the 2D windows.
3. **Measures.** The "smoothed" default in both dimensions; the spacing read from the graph;
   the 2D path through the internal lift, with the drawn 2D shapes of E044 as a test.
   - Done (2026-12-09). `measure_edges(graph, label)` defaults to "smoothed" and takes a
     Volume; `graph.build` and `Refiner.run` record `spacing`, `ndim` and `img_shape` in
     `graph.graph`, which the measures and densities read (`create_graph` leaves the spacing
     unset, as it receives none). The "voxel" method now also runs in 2D.
   - Check: the internal lift equals vasynth's lift exactly, edge by edge, on 16 2D window
     labels (about 3,900 edges) and on the drawn shapes; the drawn shapes are pyvane tests.
   - The decisions' values and thresholds (section 5.4) were added in this step.
4. **Top layer.** `extract`, `Network`, the config dicts; the example notebooks updated, with
   one 2D and one 3D example.
   - Done (2026-12-09): section 5.6. The notebooks `examples/1 - Graph creation.ipynb` (2D, a
     20x VessMAP crop at 0.454 um) and `examples/2 - 3D Analysis.ipynb` (3D) use `extract`, the
     stages one by one, the decisions and the measures, and were run to fill their outputs.
     `tests/test_pipeline.py`: the stages equal the calls one by one, the configuration's
     round trip through JSON gives the same graph, and the dimension checks.
5. **Confirmation and docs.**
   - One confirmation run of the new defaults through vasynth on the test windows, 3D and 2D:
     it must reproduce E034's best 3D pipeline and E044's 2D runs.
   - Done (2026-12-09, vasynth E048): pyvane's stages reproduce the evaluated pipelines; the
     single defaults cost where an objective's recipe differs, so the guide gives a
     per-objective table (decided).
   - The axial order (found in step 4), decided after vasynth E049: the processing works in
     the file's units, the axial correction changes the measures only (c2 above). E049 also
     found:
     - no resampling (the native grid) is not better: on the same reference it makes 25
       fewer spurs per window on confocal and 14-17 more on 10x dense and 20x; the
       resampling stays;
     - the rules' units: `z_lengths="elongation"` with `CollapseJunctions(reach=1.0)` in the
       3D default (section 5.4);
     - vasynth's scorer judges each grid against its own reference, whose tolerance grows
       with the voxel size, so grids must be compared on one reference.
   - The default smallest component stays 412 um3 (vasynth E050: 10x keeps many more
     background fragments at every lower value).
   - pyvane's tests (1188 pass).
   - Done (2026-12-09): the public guide, `docs/guide.md` (linked from the readme): the
     per-objective settings (3D recipes, 2D k), what each setting trades, the 2D options, the
     measures (radius caveat, axial correction), the known limitations (section 7b).

## 7b. Known problems left for after the redesign

Found by the visual checks (`_visual_checks`, redone for the new interface on 2026-12-09) and
older than the redesign (the same graphs on master), except the first, which the redesign
exposes by putting `BridgeGaps` in the 3D default. Decided (user, 2026-12-09): finish the
redesign first and return to them with vasynth. Worked on 2026-12-09/10 (branch
`known-problems`, vasynth E051; awaiting the user's review):

- **Gap bridging in tall labels.** In labels much taller than wide (the elongated variant, like
  confocal labels), `PlaceLeafTips` left vessel ends 2-4 voxels above or below the axis, so
  the end directions tilted along Z and `BridgeGaps` missed breaks that it bridges in round
  labels; pieces at different depths whose labels overlap in Z were joined.
- **Leaf tips in tall labels** (`PlaceLeafTips`): the residual climb above (the cause). *Not
  changed (both items): cutting the end cap's climb (within 1.5 leaf radii of the tip in XY) to
  within half a pixel of the axis depth, and moving the tip in XY to where the climb ended,
  fixed the visual checks and looked right on real stacks (moves of 1-3 voxels), but on the
  test windows it cost 10x dense +2.5 end misses per window and confocal +2 loop extras for -10
  confocal end extras; no clear net gain (user's criteria, 2026-12-10). Without the XY limit
  the cut cost confocal junction and end misses (E051).*
- **Tunnels and real loops** (`MergeTunnels`): at width 3, two thin vessels 18 voxels apart
  (radius 2, about 14 voxels of background between them) were merged as the two paths around a
  hole: the label width, 2 x the distance to the background + 1, is about 7 voxels there
  (03_tunnel_width, real_loops). *Not changed: a test on the background between the paths
  (at most 1.5 vessel radii, the radius at the two nodes) fixed the visual check but changed
  nothing on the windows, and would keep false loops along vessels whose staining marks the
  wall (the radius at the nodes is then the wall's thickness) (user, 2026-12-10).*
- **Border tips** (`MarkBorder`): a vessel leaving a face at 60 degrees was not flagged in a
  round 3D label, and a vessel running along a face had one end flagged (04_border). *Not
  changed: flagging a tip when its end, continued straight on, reaches the face inside the label
  fixed both visual checks, but on a real sparse stack it unflagged 3 of 8 changed vessels that
  visibly leave the image (bent or noisy ends) and extended ends along wrong directions. The
  flag only affects measures and the bridging, and master's rule fails more mildly (user,
  2026-12-10).*
- **A branch cut by the top face** was removed: the skeleton stops before the face (known since
  2026-11-22; 01_spur_reach, z_branches). *Not changed: keeping a leaf near the top or bottom
  face that reaches the spur reach out of its parent along z (z over the elongation) fixed the
  round visual check and gained about one junction per 20x window on vasynth, but on real
  stacks most of the leaves it kept were spurs of vessels lying against the face (E051).*
- **`CutDippedZBridges` (R1)** is a pyvane step (`graph/zbridges.py`), an option that cuts the
  raw graph's edges on the first pass; its cuts equal vasynth's skeleton-side candidates on the
  20 dev windows. `extract` passes the segmentation's contrast to the refiner.

## 7c. Review on real stacks (vasynth E052, 2026-12-10)

Every default heuristic was graded on the decisions it takes on 18 real stacks and their
projections (user's criteria: simple, interpretable, robust on real stacks). Changed (user,
2026-12-10):
- `AxialSharpening.signal_floor` (1): the sharpened label is kept only where the contrast
  before sharpening is above 1 noise level. Beyond the tissue (a stack's first or last slices)
  the sharpening alone labelled background; neutral on the synthetic windows.
- `PruneSpurs` lost the top/bottom-face exemption (a leaf whose tip lies on the first or last
  slice was never pruned): 7 of 9 such leaves on real stacks were spurs; no effect on the
  synthetic windows.
- `BridgeGaps` is in the 2D default.
- Two limitations documented in the guide: tissue tears and large vessels.
Everything else was kept.

## 8. Costs and risks

- **More names to learn** (about a dozen classes). Mitigation: `pv.extract(vol)` with defaults
  covers the common case in one call, in 2D and 3D, and `create_graph` keeps working.
- **Two ways to do the same thing** while the wrappers exist. They are thin and tested for
  equivalence.
- **Recording decisions costs time and memory.** It is a list of small records; it can be
  turned off with `record=False`.
- **2D and 3D drifting apart.** Each step declares its dimensions, and every equivalence check
  runs in both.

## 9. Questions for the user, and the answers (2026-12-08)

a. **Default threshold k, per dimension.** Decided: 3D 2.5, 2D 0.2 (noise units), with the
   per-group tables in the doc:
   - 3D, k at kq 0.75 of the real labels: 10x dense 2.34, 10x 3.72, 20x 4.5, confocal 2.36;
   - 2D, the median k of VessMAP's manual labels (E037, E043): 10x dense 0.02, 10x sparse 0.60,
     20x 0.33, all 100 crops 0.20.

b. **The axial sigma for the sharpening** (3D). Decided: an auxiliary function computes it from
   the parameters in the image file (the CZI files hold the numerical aperture and the emission
   wavelength; the refractive index is usually 1.4); it can also be given in um.

   b2 (decided 2026-12-08): the blur is estimated from the image (`pv.optics.estimate_axial_sigma`):
   the median half-maximum width of the Z profile through bright peaks on the thinnest vessels.
   On synthetic stacks it is 1.09-1.13 times the true sigma at 10x and confocal and 1.43-1.47
   times at 20x; overestimating is safe (E027). On real stacks it is stable within a group
   (10x 3.5-4.1 um, 20x 1.2-1.4 um, confocal 4.7-5.3 um, stage um). Whether the graphs keep the
   sharpening's gain with it: vasynth E047.

c. **Resampling.** Decided: not inside the segmentation. The label is an artifact that is kept
   and reused, so the image is interpolated along Z to the XY spacing first, with no loss of
   information, by a separate function (`pv.resample`, section 5.1). Checked (vasynth E046):
   - the noise level of the resampled contrast is 0.97-1.00 times the original slices', so
     the calibrated k values carry over;
   - against the evaluated orders, the graphs are as good, with 15-18 fewer spurs per window
     on 10x dense and 20x, and other classes within about 2;
   - linear interpolation (the confocal recipe's).

   c2 (decided 2026-12-08, changed 2026-12-09 after vasynth E049): every stage works in the
   units the file records (the stage step for Z), and the stack is resampled to cubic voxels
   in those units. `read_czi(..., axial_correction=1.0)` and
   `Volume.with_axial_correction(factor)` record a factor that the measures apply to Z
   distances (`Volume.measure_spacing`, `graph.graph["axial_correction"]`): the refractive
   index or the tissue shrinkage are often unknown, and the graph must not depend on them.
   Before, the factor multiplied the spacing, so a corrected stack was resampled to 1.4 times
   more slices and gave a different graph.

d. **Which steps are public.** Decided: all steps in the table, with `MergeDegreeTwo`,
   `PlaceLeafTips` and `MarkBorder` documented as housekeeping, not heuristics.

e. **Recording decisions.** Decided: on by default; vasynth's oracle and scoring tools rely on
   them.

f. **`Volume` vs `Image`.** Decided: `Volume` replaces `Image`, which is removed.

g. **Version.** Decided: pyvane 3.0, with the changes listed in the readme.

k. **One gap-bridging rule or two.** Decided: a single rule for both dimensions, even if it is
   slightly worse for one of them. vasynth E045 ran each evaluated rule in the other dimension:
   they lie on one trade-off curve, and 6 tip radii match 10 um. The rule is the radius rule
   at 6 tip radii, 45 degrees, no contrast check (section 5.4).

l. **Small components and holes.** Decided: `min_component` in physical units in both
   dimensions (um3 / um2), the 3D default converted from 500 voxels of the 10x benchmark grid;
   `max_hole` with 3D default "all" and 2D default 0.

m. **`SplitCrossings`' knob.** Decided: one knob, `bend` (45 degrees), in `then`; the width cue
   stays fixed.

Resolved by the 2D evaluation (E037-E044, user 2026-12-08), formerly questions h, i, j:
- **h. 2D defaults:** today's knob values (spur_reach 2.5); gap bridging and crossing detection
  as options, off by default.
- **i. A 2D evaluation:** done on maximum projections of thick sections (vasynth's benchmark)
  and checked on the real VessMAP crops.
- **j. "smoothed" in 2D:** the default; checked on drawn 2D shapes (E044).
