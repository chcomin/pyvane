# PruneBulges

`PruneBulges` (2D only, `pyvane/refinement/bulges.py`) removes the leaf branches of the graph that
the skeleton grew into small bumps of the label, and records the part of the label each removed
leaf stood for as spurious. It is a repeated step of the 2D default refiner, after
`MergeDegreeTwo`.

This document gives every definition the step uses, the rule it applies, the reasons for each
choice, the corner cases and how they are handled, and the alternatives that were tried and
dropped. Many choices look arbitrary out of context; each one below says what it fixes.

Contents:

1. [The idea in short](#1-the-idea-in-short)
2. [Vocabulary](#2-vocabulary)
3. [Step by step](#3-step-by-step)
4. [The rule](#4-the-rule)
5. [What happens around a node, and across rounds](#5-what-happens-around-a-node-and-across-rounds)
6. [Corner cases](#6-corner-cases)
7. [Alternatives that were dropped](#7-alternatives-that-were-dropped)
8. [Known limitations](#8-known-limitations)
9. [Numbers on real projections](#9-numbers-on-real-projections)
10. [Code map](#10-code-map)
11. [Where the evidence lives](#11-where-the-evidence-lives)

## 1. The idea in short

A thinning grows a branch into every bump of the label's outline, including the teeth of a
staircase surface. A leaf is judged by the shape of its own part of the label beyond the place
where it leaves the other branches, not by the length of its skeleton path, which depends on
where the thinning happened to stop.

1. The label is split among the graph's edges (the label map). The leaf's part is its **region**.
2. The region's outline faces the background along its **free surface**, which ends at
   **corners**, where it meets the other edges' regions.
3. A **wall** at the leaf's **mouth** (the segment between the two corners, or a line through a
   single corner) separates the region into the part on the parent's side and the **bulge** (the
   **cut**) beyond.
4. The bulge's **depth**, how far it goes beyond the wall measured inside it, decides, in three
   bands:
   - **Tiny bulges go.** A bulge of fewer than `min_bulge_voxels` (default 6) voxels is removed;
     with the default it is at most 5.74 voxels deep.
   - **Deep bulges stay.** A bulge at least `min_salient_height` (default 1) times the **typical
     radius** of the image's vessels deep is kept, whatever its shape.
   - **The bulges in between are borderline, and their shape decides.** Such a bulge is kept when
     it is at least `min_bulge_size` / 2 times as deep as its **mean width** (its area divided by
     its depth), and removed when it is blunter. The **bulge size** expresses this ratio, compared
     with `min_bulge_size` (default 1.5, a depth of 0.75 mean widths).
5. The bulge of a removed leaf is recorded as spurious (`removed_voxels`); the label itself is
   never changed.

The idea of judging a leaf by its part of the label comes from Drees et al. (2021) and Voreen;
the outline, the walls, the measures and the thresholds are pyvane's.

### Examples

Two 256 × 256 crops of real 2D projections after the pruning of the 2D default refiner
(`MergeDegreeTwo` and `PruneBulges` repeated), drawn at 4 pixels per voxel. Light blue: the label;
red: the voxels recorded as spurious (`removed_voxels`); black: the skeleton of the refined graph;
orange: the skeleton of the removed leaves. A removed leaf drawn in orange with no red was removed
with an empty cut or as a stub (section 4). Of all 256 × 256 crops of the 2,919 projections, the
first has the most voxels recorded as spurious, and the second is among the three with the most
removed leaves (counted by their tips).

![Thick vessels: 650 voxels recorded as spurious and 12 removed leaves in the crop](images/prune_bulges_large_bulges.png)

*Thick vessels (projection `new_kaila_Oct_19_2026_Het_1__CD31_120__488_larger_right-01`, rows
1939-2194, columns 728-983): 650 voxels recorded as spurious. 12 removed leaves have their tip in
the crop; their cuts hold 3 to 138 voxels, 5 of them more than 80: large blunt bulges, each cut at
its mouth.*

![Dense network of thin vessels: 50 removed leaves and 206 voxels recorded as spurious in the crop](images/prune_bulges_many_leaves.png)

*A dense network of thin vessels (projection `cortex_Hyperoxia_1_Year_CTL2_B3_good`, rows
772-1027, columns 689-944): 206 voxels recorded as spurious. 50 removed leaves have their
tip in the crop; the cuts of 40 of them hold fewer than `min_bulge_voxels` (6) voxels (4 empty),
and the largest 19.*

## 2. Vocabulary

All neighborhoods are 2D. **Face neighbors** share an edge (4-neighborhood); **full neighbors**
share an edge or a corner (8-neighborhood). Connected pieces are taken with full neighbors unless
said otherwise.

| Term | Definition |
|---|---|
| **Leaf** | An edge of the graph with an end of degree 1 (the **tip**) and the other of degree 3 or more (the **parent**). |
| **Crossing** | A stretch of label voxels along the image's sides: a connected piece (full neighbors) of the label voxels in the first and last rows and columns. It can turn a corner of the image. |
| **Border leaf** | A leaf that owns a crossing when the run starts (`border.crossing_owner_tips`): each crossing goes to the edge whose region holds most of its voxels in the label map; among equal counts, to the longer skeleton path, then to the smaller label-map id. A border leaf is a vessel leaving the image, so it is never judged. |
| **Label map** | `map_label_to_centerline` + `centerline_map_to_edges`: every label voxel gets the id of the edge whose centerline reaches it by a watershed of the label's distance transform, flooding outwards from the skeleton voxels. Region boundaries fall where the label is thinnest between two paths, and a thin branch does not take voxels of the thick vessel it leaves. The image's outside counts as background. |
| **Leaf region** (`leaf`) | The leaf's voxels in the label map. |
| **Other regions** (`other`) | The voxels of every other edge in the label map, not only the edges at the parent. |
| **Surface voxels** | Label voxels with a face neighbor in the background (`_surface_voxels`). For this, the outside of the image counts as label. |
| **At surface** (`at_surface`) | The surface voxels plus the voxels on the image's four sides, so a region cut by a side has an outline there. |
| **Candidate corner voxels** | The leaf region's at-surface voxels that have a full neighbor in another region. |
| **Corner groups** | The connected pieces of the candidate corner voxels. A group can be long: a strip of the leaf region running along the label's surface beside another region. |
| **Free surface** | The leaf region's at-surface voxels that are not candidate corner voxels: the part of its outline that faces the background. |
| **Runs** | The connected pieces of the free surface. |
| **Main run** | The largest run. Among runs of the same size, the one with a voxel nearest the tip's center. |
| **Corner** | In each corner group the main run touches (full neighborhood), the group's voxel nearest the main run: where the outline leaves the other regions. |
| **Structure** | From the number of corner groups the main run touches: 2, "two corners"; 1, "one corner" (both ends of the outline meet in one group, a mouth too narrow to measure); 0, "no corner". With no free surface at all, "no free surface". Three or more groups raises an error; it was never seen on real labels. |
| **Stub** | A leaf whose structure is "no free surface" or "no corner": nothing of it sticks out of the label. |
| **Mouth** | With two corners, the segment between them. |
| **Wall** | A band of voxels across the leaf at its mouth. **Mouth wall**: the voxels whose centers lie within `WALL_HALF_WIDTH` of the mouth segment (two corners). **Corner wall**: of the leaf's voxels whose centers lie within `WALL_HALF_WIDTH` of the line through the corner perpendicular to the leaf's centerline direction there, the connected piece holding the corner (one corner). |
| **`WALL_HALF_WIDTH`** | √2/2 + 1e-9 voxels. A band that wide around a line cannot be crossed by a path through full neighbors. The 1e-9 makes voxels exactly √2/2 away part of the wall in any coordinate frame. |
| **Pieces** | The connected pieces of the leaf region minus the wall. |
| **Parent side** | The pieces that have a full neighbor in another region away from the wall: other-region voxels next to the wall are left out of this test. |
| **Path voxels** | The leaf's skeleton path voxels and its tip voxel. |
| **Cut** (the **bulge**) | The pieces that hold voxels of the main run and are not on the parent side; of these, the ones the path voxels go into, or all of them if the path goes into none. These are the leaf's spurious voxels. |
| **Inside distance** | The length of the shortest path between two voxels through a given set of voxels, with steps of 1 between face neighbors and √2 between diagonal ones (`_nearest_inside`, Dijkstra). |
| **Depth** | The largest inside distance, through the cut and the wall's leaf voxels, from any wall voxel to a cut voxel, plus half a voxel (`_inside_depth`). 0 if the cut is empty. |
| **Area** | The number of voxels in the cut. |
| **Mean width** | Area / (depth − ½): the bulge's width averaged along its depth, both counted from the wall's voxel centers. A band of cut voxels n rows deep and w columns wide has mean width w. It is not computed by the code; the bulge size contains it. |
| **Bulge size** | 2 (depth − ½)² / area = 2 (depth − ½) / mean width. NaN for an empty cut. |
| **Typical radius** | Twice the mean, over all label voxels, of their distance to the label's surface (distance to the nearest background voxel minus ½). For a strip of half-width r it is r; for a network it is an area-weighted radius. One value per image (`typical_radius`). |
| **Salient height** | `min_salient_height` × the typical radius. |

A small example (from the tests): a bump on a vessel. `L` is the leaf region, `o` another region,
`.` background.

```
.......
..LLL..        free surface: the L voxels facing the background (rows 1-3 and the sides)
..LLL..        candidate corner voxels: the L voxels touching an o (rows 3-4, columns 2 and 4)
..LLL..        main run: the one run of free surface
ooLLLoo        corners: (3, 2) and (3, 4), the group voxels nearest the main run
ooooooo        structure: two corners; mouth: the segment from (3, 2) to (3, 4)
```

## 3. Step by step

For each leaf at a node of degree 3 or more that is not a border leaf, `cut_bulge` does the
following (coordinates in a box around the leaf's region, one voxel wider on each side).

### 3.1 Regions

The label map is made once per call of the step (`LeafMaps`), from the current graph and the
label as given. The leaf's region and the other regions are read from it. An edge with no id in
the map (none of its path voxels lies in the label) is treated as "no free surface", a stub.

### 3.2 Outline, corners and structure (`leaf_outline`)

1. Candidate corner voxels: the leaf's at-surface voxels with a full neighbor in another region.
2. Free surface: the leaf's other at-surface voxels; runs: its connected pieces.
3. No run: "no free surface". Otherwise the main run is the largest run, ties broken by the run
   with a voxel nearest the tip's center.
4. Corner groups: connected pieces of the candidate corner voxels. Only the groups the main run
   touches count: they are the two ends of the outline that sticks out of the label.
5. In each counted group, the corner is the voxel nearest the main run.

Why each part:

- **Other regions of every edge, not only those at the parent.** Where the label map gives the
  leaf's surroundings to a neighboring vessel, the edges at the parent lose the corners of about a
  fifth of the leaves.
- **The voxel nearest the main run.** A corner group can be a long strip running along the
  parent's surface between the leaf and another region; its far end is not where the leaf leaves
  the label. The voxel nearest the main run is where the outline actually turns.
- **Only the main run, and the largest one.** Leaves with several runs are rare (21 of about 53,000
  short leaves in the first catalogue); the other runs and the groups they touch belong to nothing
  that sticks out of the label. The tie on size goes to the run nearest the tip because the tip
  is where the leaf sticks out.
- **The structure from the groups the main run touches.** Earlier versions decided the corners by
  the side of the leaf's path or filled a missing corner from the other side; both failed on
  blobs and on leaves alongside their parent and were dropped (section 7).

### 3.3 Wall

- **Two corners: the mouth wall.** All voxels (not only the leaf's) whose centers lie within
  `WALL_HALF_WIDTH` of the segment between the corners. The segment, not the infinite line: a
  branch that winds back past the line's extension is not cut in two.
- **One corner: the corner wall.** The leaf's centerline is its skeleton path from the parent's
  center to the tip's center, smoothed along its length (`smooth_path`, `LENGTH_SIGMA` = 1 point,
  as for edge lengths). Its direction at the vertex nearest the corner is taken between the
  vertex's two neighbors. The line through the corner perpendicular to that direction is the
  wall's line; of the leaf's voxels within `WALL_HALF_WIDTH` of it, the wall is the connected
  piece holding the corner. A band that narrow is connected along its line, so it crosses the
  leaf from the corner whatever the direction, even through a neck one voxel wide, and it ends
  where the leaf does. Leaf voxels on the same line elsewhere, such as across a hole in the label,
  are not part of it. A zero direction gives an empty wall, hence an empty cut.

Why `WALL_HALF_WIDTH` and not a thinner line: with half a diagonal, no path through full neighbors
crosses the wall, so the pieces on each side are really separated; a mouth lying along a staircase
outline cuts nothing, since the steps fall inside the wall. Why the 1e-9: voxels exactly √2/2 from
the segment fell in or out of the wall depending on float rounding, which depends on where the
coordinates start; in the full check, the wall changed with a shift of the frame in 613 leaves.

### 3.4 Cut (`_beyond_wall`)

1. **Pieces**: the leaf region minus the wall, connected pieces.
2. **Parent side**: the pieces with a full neighbor in another region, ignoring other-region
   voxels that touch the wall. Those are left out because the other region's voxels at a corner
   also touch the leaf voxels just beyond the wall beside the corner, which would put the whole
   bulge on the parent side.
3. **Candidates**: the pieces that hold main-run voxels and are not on the parent side. The main
   run can continue past a corner on the parent side, so holding main-run voxels alone is not
   enough.
4. **Path rule**: of the candidates, keep those the path voxels go into; if the path goes into
   none, keep all.

The wall's own voxels stay in the label: they are the outline's new stretch after the removal.

Why the path rule takes all pieces when the path enters none: the leaf exists because the label
bulges out beyond the wall, and no piece is more the leaf's than another; many such leaves are
spurious and their bulges should be recorded. When the path does enter some pieces, the others
are features beside the leaf (strips of the label along the wall, another protrusion) that the
leaf does not explain. Keeping only the piece nearest the path was tried and dropped: where the
path enters none, "nearest" is decided by less than a voxel in thousands of leaves.

Consequences, all intended:

- A branch that winds back over the mouth line's extension is taken whole (142 cuts on all
  projections had a piece away from the mouth segment; all were long winding branches).
- If the part beyond the wall touches another region (the rim of a hole in the label, a bulge that
  joins another vessel), it is on the parent side and the cut is empty.
- A cut can be in several pieces: the wall splits the teeth of a shallow bump. With the wall's
  voxels added, a cut is one piece unless the wall itself is in pieces (section 6).

### 3.5 Measures

- **Depth** (`_inside_depth`): inside distances from all the wall's leaf voxels, through the cut
  and those wall voxels; the largest over the cut, plus half a voxel (the label's surface lies half
  a voxel beyond the farthest voxel's center).
- **Area**: the cut's voxel count.
- **Bulge size**: 2 (depth − ½)² / area, that is 2 (depth − ½) / mean width.

Meaning of the bulge size. It compares the bulge's depth with its mean width: depth − ½ is the depth
from the wall's voxel centers, and area / (depth − ½) is the mean width along it. Reflect the bulge
across its mouth: the bulge and its mirror image form a closed shape of length 2d and area 2A, whose
aspect ratio (length squared over area, as the aspect ratio of a wing, span² / area) is (2d)² / 2A =
2d²/A. The bulge size is that ratio, with the depth less its half voxel so that depth and area both
count from the wall's voxel centers: the area counts the cut's whole voxels starting one voxel
beyond the wall's centers, and the depth less ½ runs from the wall's centers to the farthest voxel's
center. With this, a band of cut voxels n rows deep and w columns wide has bulge size exactly 2n/w:

| Shape | Bulge size |
|---|---|
| a single voxel | 2 |
| two voxels side by side along the mouth | 1 |
| three in a row along the mouth | 0.67 |
| band as deep as half its width | 1 |
| half disk, any size | 4/π ≈ 1.27 |
| band as deep as its width | 2 |
| band twice as deep as its width | 4 |

Without the half-voxel correction a single voxel had bulge size 4.5, more elongated than most
branches; 4,056 of about 34,700 two-corner cuts on 48 samples had fewer than `min_bulge_voxels`
(6) voxels.

Why the depth is measured inside the bulge:

- It follows a curved branch, so a hook counts its whole length.
- It does not depend on where the skeleton path or the tip happens to end: the same cut and depth
  come out with the path stopped inside the vessel or extended to the end of the label (tested).
- Width barely enters it: on a round blob the farthest voxel can sit to the side, but in the
  case checked that added about one voxel over the perpendicular height. Where the inside
  depth exceeds the perpendicular height by more (232 of 21,703 leaves near the decision by more
  than 2 voxels), the bulge is a thin branch leaving at a slant or curving, and the inside depth is
  the right one.
- It is measured from every piece of a wall the background splits: each piece lies on the mouth,
  and measuring from the largest piece only adds the detour around the gap (section 6).

Why the mean width and not a width measured somewhere: a bulge has no single width. Some are
half domes, some thin out with depth, some have a neck. The mean width comes from the area and
the depth alone, with no choice of where or in which direction to measure (section 7 lists the
widths tried).

## 4. The rule

The depth is the main measure. A leaf that is not a stub falls in one of three bands:

1. **Too small to measure: removed.** A bulge of fewer than `min_bulge_voxels` (6) voxels is a
   tooth of the label's staircase outline, whatever its shape. Such a bulge is shallow by
   construction:

   With the default `min_bulge_voxels`, the areas removed are 1 to 5 voxels:

   | Area (voxels) | 1 | 2 | 3 | 4 | 5 |
   |---|---|---|---|---|---|
   | Largest depth on all projections | 1.91 | 3.33 | 4.33 | 5.33 | 5.74 |

   A single voxel can be 1.91 deep: its distance from the wall can be a diagonal step (√2), plus
   the half voxel to the surface.
2. **Deep: kept.** A bulge at least the salient height deep (`min_salient_height` × the typical
   radius, by default 1 typical radius) sticks out of the label farther than the vessels' radius:
   a salient feature of the image, whatever its shape.
3. **In between: borderline, decided by shape.** The bulge is kept when its depth is at least
   `min_bulge_size` / 2 times its mean width, (depth − ½) ≥ `min_bulge_size` / 2 × area /
   (depth − ½), and removed when it is blunter; with the default `min_bulge_size` (1.5), that is
   0.75 mean widths. In the code this reads bulge size ≥ `min_bulge_size`, since bulge size =
   2 (depth − ½) / mean width.

The band of small bulges is checked first. So a bulge of fewer than `min_bulge_voxels` voxels is
removed even when it is deeper than the salient height. With the defaults, this happens only in
images of thin vessels (typical radius 5.26 voxels or less): 2,207 of the 291,214 small bulges on
all projections, of 3 to 5 voxels and a mean width of 1 to 2 voxels (the lines of the
`min_bulge_voxels` item below).

`_judge_leaf`, in this order:

| Order | Condition | Decision | Recorded value / threshold |
|---|---|---|---|
| 1 | stub ("no free surface", "no corner", or no region in the label map) | remove, record nothing | 0 / `min_bulge_voxels` |
| 2 | area < `min_bulge_voxels` (6), an empty cut included | remove, record the cut | area / `min_bulge_voxels` |
| 3 | depth ≥ salient height (`min_salient_height` × typical radius, default 1 × typical radius) | keep | |
| 4 | bulge size < `min_bulge_size` (1.5) | remove, record the cut | bulge size / `min_bulge_size` |
| 5 | otherwise | keep | |

The same rule applies to leaves with one corner and with two; only the wall differs.
`min_salient_height=None` turns step 3 off: every bulge of `min_bulge_voxels` or more is then
decided by its shape.

On all projections with the defaults (section 9), 82% of the bulges of `min_bulge_voxels` (6)
voxels or more are kept by their depth alone. The shape decides the remaining 18% (353,234 leaves).

What each threshold means and where it comes from:

- **`min_salient_height` = 1 (typical radius), the main setting.** It splits the bulges that are
  kept for their depth from the borderline ones. With the default, a bulge that sticks out of the
  label farther than the vessels' typical radius is kept whatever its shape. A
  `min_salient_height` of 1.5 was tried first; the blunt bulges between 1 and 1.5 radii deep
  looked borderline, and keeping them is the safer choice. On all projections, lowering it from
  1.5 to 1 keeps 63,648 more leaves. The typical radius is one value per image and scales with
  the voxel size.
- **`min_bulge_voxels` = 6.** A cut of 5 voxels, the largest the default removes, takes few
  shapes: strips along the mouth one voxel deep, clumps two rows deep, small blocks with one voxel
  on top, L shapes three voxels deep, and rarely a line one voxel wide (25 of 730 five-voxel cuts
  on 48 samples had bulge size above 3). All but the lines are teeth of the staircase outline; the
  lines were judged borderline and are removed. These small cuts are also where the measures are
  least stable.
- **`min_bulge_size` = 1.5, a depth of 0.75 mean widths.** Set by eye on 10 leaves drawn at random
  in each range of bulge size (cuts of `min_bulge_voxels` or more): below 1.27 (blunter than a
  half disk) clear removals, 1.27 to 1.5 very likely removals, 1.5 to 2 likely branches, 2 to 2.5
  very likely branches. A `min_bulge_size` of 1.5 means a band three quarters as deep as it is
  wide, a bit more elongated than a half disk (0.64 mean widths deep). Reflected across the
  mouth, the threshold is a shape `min_bulge_size` times as long as it is wide, which is where the
  factor 2 in the bulge size comes from.
- **Why a minimum area and not an area salience.** Area grows with width, so a salience by area
  would keep large blunt domes that are no deeper than small ones; salience is about how far the
  bulge sticks out, which is the depth. The flattest shapes are always small (at most 36 voxels
  below bulge size 0.5), but blunt shapes reach hundreds of voxels.

## 5. What happens around a node, and across rounds

`_prune_bulges` runs one round:

1. The label map and the salient height are computed once.
2. At every node of degree 3 or more, each leaf that is not a border leaf, and that the rule has
   not kept in an earlier round of the same run (below), is measured and judged. A self-loop counts
   twice in the degree.
3. **A node keeps at least two edges.** If removing all its removable leaves would leave fewer
   than two edges, the removable leaves are ranked by measure / threshold (nearest to being kept
   first) and the first ones are spared, as in Voreen. The measures of different removals are
   mixed in this ranking: with the defaults, a 5-voxel cut has 5/6 = 0.83 (area /
   `min_bulge_voxels`), a bulge size of 1.4 has 1.4/1.5 = 0.93 (bulge size / `min_bulge_size`).
   Example (tests): a node with a 5-voxel one-corner stub and a 3-voxel leaf keeps the stub.
4. Each removed leaf: the voxels of its path that lie in its cut go to `Context.removed_paths` (a
   stub, with no cut, records none), its cut to `Context.removed_voxels`, and the decision of its tip records the
   measure, the threshold and the cut (`Decision.removed_voxels`). The edge is removed, and the
   tip if it is left alone.
5. Nodes left with two edges are merged (`merge_degree_two_nodes`). A spared leaf left alone
   with one edge beyond its node becomes, merged with that edge, a longer leaf whose mouth is at
   the next junction: a new leaf for the next round. The step is repeated by the refiner with
   `MergeDegreeTwo` until nothing changes.

**Kept leaves stay kept.** A leaf the rule keeps is recorded by its identity (`_leaf_identity`: its
tip, its parent and its skeleton path) in `Context.extras` for the run, and it is not judged in the
later rounds while that identity holds. No round creates a tip (a removal leaves the parent with
degree 2 or more, and merges remove nodes of degree 2), so every later leaf has a tip that existed
before; what a merge changes is its parent and path, which makes it a new leaf that is judged.
The marks live in the run's context, not in the graph, so nothing is left on the edges.

**Border leaves are marked by the refiner.** `Refiner.run` marks the tips of the border leaves
with the node attribute `border` before any step runs, on the graph it receives, and again after
the passes; it moves no tip, and a mark is never removed. A leaf whose region merely touches a
side is not a border leaf: a spur beside a vessel that crosses the side reaches it by a voxel or
two, and the thinning often ends a vessel cut by the side with a fork whose two short arms split
the crossing. Giving each crossing to one edge keeps one branch per vessel leaving the image,
whatever the direction of its end; the other arm of a fork, or the spur, is judged like any leaf.
The marks are not recomputed after a round, for the same reason as the kept marks: the label map
moves by a few voxels after removals (recomputed after each round on all 2,919 projections, the
ownership dropped 1,109 marked tips). A merge can join an edge that owns a crossing to a kept
leaf, making a longer leaf that owns it without a mark; all 1,834 such leaves on those projections
were kept by their depth, and the marking after the passes marks them.

The earlier test (`border.is_border_leaf`: the tip within 2 vessel radii + 1 voxel of a side and
the last 3 tip radii within 60° of its normal) was set on 3D stacks against spurs grown along z.
In 2D it missed vessels leaving the image at a slant, whose skeleton end the thinning bends along
the side, and it depended on the radius at the tip and on where the thinning stopped the tip.
`PruneSpurs` still uses it.

Why: the bulge is the label's, which never changes, but each round makes the label map again from
the remaining edges. A removed leaf's voxels go to its neighbors, and the watershed boundaries of
leaves around it can move by a few voxels at their junctions, even about 20 voxels away. Judged
again, a leaf's corners could move by those voxels, or a removed sibling's voxels could join its
region and its mouth then span both bumps (in one traced case, the cut went from 9 to 18 voxels at
the same depth, halving its bulge size). Without the marks, 31 of the 27,285 leaves kept on the 48
check samples were removed in a later round. With them, later rounds remove only leaves made by
merges (9 on those samples). Spared leaves are not marked: the rule removed them, and they are
judged again.

The label is never changed. A first version cut the removed voxels out of the label during the
refinement; it was dropped because later rounds and steps would then judge on the result of
earlier decisions, compounding errors. `Extraction.removed_voxels` is the union of the cuts.

## 6. Corner cases

| Case | What happens | Why |
|---|---|---|
| Leaf region entirely inside the label (no free surface) | stub, removed, nothing recorded | nothing sticks out. 625 on all projections. |
| Main run touches no corner group | "no corner", a stub | never seen on real projections. |
| Main run touches 3 or more groups | `ValueError` | never seen on real projections; an error rather than a silent guess. |
| Several runs of free surface | only the largest (ties: nearest the tip) counts | the others belong to nothing that sticks out. |
| Long corner group along the parent | corner = its voxel nearest the main run | the far end is not where the leaf leaves the label. |
| Mouth along a staircase outline | the steps fall inside the wall; small or empty cut | the steps are not a bulge. |
| Voxels exactly √2/2 from the wall's line | part of the wall | `WALL_HALF_WIDTH` includes them in every frame. |
| Mouth segment leaves the leaf (crosses background or another region) | the wall is in pieces; depth measured from all pieces | 11,651 leaves. Each piece lies on the mouth; measuring from the largest piece only would add the detour around the gap (856 leaves by more than a voxel, for example strips along the wall measured along their length instead of across). |
| Cut in several pieces | allowed | the wall splits the teeth of a shallow bump. 15,814 two-corner cuts; with the wall's voxels all but 691 are one piece, and those 691 have the wall itself in pieces. |
| Part beyond the wall touches another region (hole rim, bulge joining another vessel) | on the parent side; empty cut; the leaf is removed and nothing recorded | the region is not a free bulge. 4 leaves in the wall check on all projections. |
| Branch winding back past the mouth line's extension | taken whole | the wall is the segment, and pieces are taken whole. |
| Path stops before the wall, or the tip lies on the mouth line | no effect on cut or depth; with the path in no piece, all candidate pieces are kept | the measures come from the label only. This is the case that broke the old tip-based height. |
| Path enters some pieces | only those are kept | the others are strips or protrusions beside the leaf. 9,686 cuts shrank on all projections when this rule came in. |
| One corner, zero centerline direction | empty wall and cut; removed by the area rule | no direction to place a wall across. |
| One-corner stub sticking into a hole | the corner wall's band piece stops at the hole; the rim across the hole is not cut | the band is the piece holding the corner. |
| Very small leaves (fewer than `min_bulge_voxels` voxels beyond the wall) | removed whatever their shape | teeth; measures unstable at that size. 291,214 on all projections with the default (6). |
| Deep but blunt bulge (depth ≥ salient height, bulge size < `min_bulge_size`) | kept | judged borderline by eye; keeping is safer. |
| Border leaf (owns a crossing) | never judged | it is a vessel leaving the image. |
| Leaf whose region touches a side but owns no crossing (a spur reaching the side by a voxel or two, the arm of a fork at a cut end that holds less of the crossing) | judged like any leaf | the vessel leaving the image is the edge that owns the crossing. |
| Fork whose two arms hold a crossing equally | the arm with the longer skeleton path is the border leaf | one branch per vessel leaving the image. |
| Leaf holding two crossings separated by background | a border leaf if it owns either | each crossing is given on its own. |
| Vessel leaving the image whose skeleton turns inward before the side | its leaf owns the crossing and is a border leaf, though it points away from the side | the crossing, not the leaf's direction, decides. |
| Node would lose too many edges | the removable leaves nearest their threshold are spared | a node keeps two edges. |
| A leaf kept in a round, its edge unchanged | not judged again in the run | the label map shifts after removals; the bulge does not. |
| A spared leaf merged with the edge beyond its node | judged as a new leaf | its mouth is now at the next junction. |

## 7. Alternatives that were dropped

**Height (depth) measures.**

- *Drees et al.'s formula*, (length − inner length + tip radius) / mean radius, with the tip
  radius as the tip's distance to the background: the tip radius underestimates how far the label
  goes on past the tip.
- *Path length beyond the mouth + tip stretch* (the version before the current one): the stretch
  was the inside distance from the tip to the surface voxel farthest from the mouth line among
  those no farther from the tip than from the line. It failed when the tip lay on the mouth line
  (no candidate: depth about 0.5 for lobes 6-11 voxels deep; on 48 samples, 167 removed leaves
  had lobes deeper than 3 voxels);
  wiggling paths inflated the length; leaves whose path did not cross the mouth needed a separate
  definition that measured slivers along the vessel; and the mouth segment's voxels were found
  with `np.round`, which rounds half to even and so depended on the box's position.
- *Inside distance to the old stretch's top*: low when the path curls back near the mouth.
- *Perpendicular height from the mouth line*: too short for branches that leave at a slant or
  curve.
- *Line of sight* (perpendicular distance for voxels the wall can see, inside distance for hidden
  ones): proposed against width leaking into the depth; the leak turned out to be about one voxel
  at most, and perpendicular distances are wrong on slanted branches.

**Widths (for a depth / width ratio).**

- *Corner distance* (the old radius, half the corner distance + ½): includes strips and other
  protrusions beside the leaf.
- *Footprint* (extent along the mouth of the cut voxels touching the wall): equals the mouth in
  most leaves, because the vessel's convex surface beyond the chord between the corners leaves a
  thin strip of cut along the whole wall; it is right only for cuts that are only that strip.
- *Section a few voxels beyond the mouth*, or *voxels at a given inside distance*: both run
  parallel to the mouth for a branch leaving at a slant, so they measure width / sin(angle).
- *Largest inscribed disk*: direction-free, but gives the largest width, not the neck.
- The mean width (area / (depth − ½)) replaced them: it needs no place or direction to measure.

**Cuts.**

- *Half plane beyond the mouth line*: which side is the bulge's was decided by the parent's
  center, which can lie on the bump's side; replaced by the wall, which changed 76 removed leaves'
  cuts on all projections, most from nearly empty to the whole bump.
- *One-corner cut from the label map* (voxels mapped to path voxels beyond the cut point): a stub
  whose path is one voxel cut nothing; then a *line cut keeping the piece at the tip*: cut hole
  rims; then a *segment sampled from the corner*: stopped at diagonal necks. The band piece through
  the corner replaced them.
- *Nearest piece to the path*: arbitrary where the path enters none (above).
- *Corners by the side of the path, filling a missing corner*, and *a vessel tube model* (bulge =
  label outside discs along the other edges): the tube was too thin in thick vessels and junction
  blobs, and the radius estimates made it worse.

**Rule.**

- *One-corner leaves by length alone*: dropped with the length; the area-based bulge size needs no
  mouth width, so one-corner leaves use the same rule.
- *`min_salient_height` 1.5 and `min_bulge_size` 2.5* (old rule): set for the old height, where
  2.5 was needed to remove the teeth of 2x-upsampled labels. The new thresholds were set by eye on
  the new measures.
- *Salience by area*: keeps large blunt domes (section 4).

## 8. Known limitations

- **2D only.** `cut_bulge` raises in 3D; 3D uses `PruneSpurs`.
- **The strip along the wall.** Where the vessel's surface bulges past the straight mouth, the
  cut holds a thin strip along the whole wall besides the branch. It is spurious and rightly
  recorded, but its area raises the mean width of the branch next to it (lowers its bulge size).
- **Thin necks.** The mean width sees the bulge as a whole: a wide head on a thin neck reads as
  blunt. A neck measure was discussed and not added.
- **Branches the thinning does not grow.** The Lee thinning (pyvane's default) erodes a protrusion
  of even width back to the junction (vasynth E020), so some real protrusions have no leaf at all
  and are never judged.
- **The label map decides the regions.** Corners and walls follow the watershed boundaries
  between regions; a region boundary in the wrong place moves the corners.
- **Mixed measures in the node ranking.** Sparing ranks removals by value / threshold across
  different measures (area, bulge size).
- **One typical radius per image.** In images with very different vessel calibers the salient
  height is the area-weighted average's.
- **Thresholds set by eye** on random leaves of 2,919 real 2D projections, not against ground
  truth.
- **Stability not rechecked.** The stability of the graph under rotation and 2x upsampling was
  measured for the old rule (length + stretch over the corner radius), not for this one.

## 9. Numbers on real projections

The rule on all 2,919 cached projections (`outputs/prune_bulges_check/all_leaves_rule.csv`,
regularized labels, raw graph = Lee thinning + build + `MergeDegreeTwo`, one round, border leaves
left out by the earlier test, `is_border_leaf`), with the default thresholds (`min_bulge_voxels` 6, `min_salient_height` 1,
`min_bulge_size` 1.5):

| Band | Decision | Reason | All | Two corners | One corner |
|---|---|---|---|---|---|
| stub | removed | no free surface | 625 | | |
| too small | removed | empty cut | 78,087 | 71,685 | 6,402 |
| too small | removed | cut of 1 to `min_bulge_voxels` − 1 voxels | 291,214 | 286,642 | 4,572 |
| deep | kept | depth ≥ `min_salient_height` × typical radius | 1,561,748 | 1,559,290 | 2,458 |
| borderline | kept | bulge size ≥ `min_bulge_size` (depth ≥ `min_bulge_size` / 2 mean widths) | 115,852 | 115,709 | 143 |
| borderline | removed | bulge size < `min_bulge_size` (depth < `min_bulge_size` / 2 mean widths) | 237,382 | 237,381 | 1 |

2,284,908 leaves: 1,677,600 kept, 607,308 removed (before the node sparing of section 5). Of the
1,914,982 bulges of `min_bulge_voxels` or more, 82% are deep and 18% borderline. No cut voxel is
ever unreached from its wall. No leaf has the structure "no corner".

## 10. Code map

`pyvane/refinement/bulges.py`:

| Name | Role |
|---|---|
| `PruneBulges` | the step; parameters `min_bulge_size` (1.5), `min_salient_height` (1.0, the main setting), `min_bulge_voxels` (6) |
| `_prune_bulges` | one round: measure, judge, spare, remove, record, merge (section 5) |
| `_leaf_identity` | a leaf's identity across rounds: tip, parent, path |
| `border._mark_border`, `border.crossing_owner_tips` | the border leaves' tips, marked by `Refiner.run` before and after the passes (section 5) |
| `_judge_leaf` | the rule (section 4) |
| `cut_bulge` | regions, outline, wall, cut and measures of one leaf; returns `structure`, `corners`, `cut`, `depth`, `area`, `bulge` |
| `LeafMaps` | the label map, surface voxels, edge ids and boxes, once per round |
| `leaf_outline` | free surface, runs, main run, corner groups, corners, structure (3.2) |
| `STUBS` | the structures with nothing sticking out |
| `_mouth_wall`, `_corner_wall` | the two walls (3.3) |
| `bulge_region`, `corner_region` | the cut for each structure, from a mask of the leaf (used by tests) |
| `_beyond_wall` | pieces, parent side, candidates, path rule (3.4) |
| `_inside_depth`, `_nearest_inside` | the depth and inside distances (3.5) |
| `typical_radius` | the image's typical vessel radius |
| `WALL_HALF_WIDTH`, `HALF_VOXEL`, `LENGTH_SIGMA`, `FULL_NEIGHBORHOOD` | the fixed geometric constants |

Tests: `tests/graph/test_bulges.py`, and for the border leaves `tests/graph/test_border.py`.

## 11. Where the evidence lives

The checks and figures behind these choices are outside the repository, in the development
folder (`pyvane_dev/outputs`), each with a README:

- `bulge_region/`: the vessel tube model and the first corner definitions (2026-12-20).
- `leaf_catalogue/`: every leaf of the 2,919 projections with its corner measures.
- `prune_bulges_check/`: the outline, walls, cuts, path rule, depth and width comparisons, the
  thresholds by eye (`size_range_*.png`, `small_cut_5.png`, `salient_radius.png`), the run on all
  projections (`all_leaves_rule.py`) and its flagged cases (`split_wall*.png`, `threshold_*.png`),
  the rounds (`rounds.py`, `rounds_kept_then_removed.png`), whole projections (`global_*.png`) and
  the 256 x 256 crops with the most voxels recorded and the most leaves removed (`best_crops.py`,
  `crop_view.py`, the examples of section 1).
- `border_check/`: the border leaves: leaf regions touching a side, tip caps, crossings and their
  owners, the leaves left unmarked and what the rule does with them, and the marks across rounds
  (2026-12-23).
- `gtfree/run2_pruning/`: the earlier cut bulge (length + stretch) and its failures.
