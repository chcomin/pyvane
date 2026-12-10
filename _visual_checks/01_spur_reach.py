# %% [markdown]
# # PruneSpurs: leaf branches
#
# Rule (`PruneSpurs(reach)`, `guided.prune_leaves`): a leaf branch is removed if it reaches
# less than `reach` parent radii out of its parent vessel in the image plane (the bulge length:
# largest in-plane distance to the parent centerline, minus the parent radius, plus the tip
# radius; the parent radius is the mean radius along the parent centerline). Exceptions:
#
# - 3D: a leaf whose tip matches a tip of the graph of the label projected along z (the
#   *projection guide*, itself pruned with the same `reach`) is kept for good;
# - 3D: a leaf whose tip is on the top or bottom face is kept;
# - a leaf whose label reaches an XY face and whose end points to it is kept (`border.py`).
#
# Sweep: off (the step left out), 1.5, 2 (the 3D default), 2.5 (the 2D default), 4. The
# other steps are those of the default refiner of the dimension (`refine.default(ndim)`).
#
# Units: pyvane measures radii with the distance transform, about r + 1 for a tube drawn
# with radius r (the distance from the axis to the nearest background voxel). The scenes below
# give protrusions in drawn radii; a protrusion of p drawn radii r measures about
# (p r + 1) / (r + 1) radii for pyvane.
# Figures: see `README.md` for the legend. In 3D, the bottom row is the XZ projection. In the
# `PruneSpurs off` column, each leaf attached to a junction is annotated with what the rule
# measures: its reach in parent radii (removed below `reach`), G if it matches a tip of
# the projection guide (white crosses) and B if the border exemption applies.

# %%
import sys
from pathlib import Path

HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
sys.path[:0] = [str(HERE), str(HERE.parent)]

from labels import Sample, Scene, side_branch  # noqa: E402
from pipeline import OFF  # noqa: E402
from report import Report  # noqa: E402

from pyvane import refine as ref  # noqa: E402

report = Report("01_spur_reach")
SPUR_VALUES = [OFF, 1.5, 2.0, 2.5, 4]

# %% [markdown]
# ## Comb
# A vessel (radius 3) along x with five side branches (radius 2) protruding 0.5, 2, 2.5,
# 4.5 and 6 drawn parent radii out of it, alternately up and down; two of them leave at 45°.
#
# **What to look for**
# - The rule measures the reach across the parent vessel, so a branch leaving at 45° measures
#   less than its length: the 2.5-radii branch at 45° measures about 1.1, the 2-radii one about
#   1.7, the 4.5 one about 3.4 and the 6-radii one at 45° about 4.3 (the leaf notes). The
#   0.5-radii bump gives no skeleton branch.
# - Both defaults (2 in 3D, 2.5 in 2D) remove the 1.1 and 1.7 branches and keep the 3.4 and
#   4.3 ones, in 2D and 3D alike: the projection guide is pruned with the same `reach`. Off
#   keeps every branch; 4 keeps only the 4.3 one (and the guide-matched ones in 3D).
# - Elongated: the bumps on the top and bottom surfaces grow spurs along z (visible in the XZ
#   row with `PruneSpurs off`); they must be removed at the default without removing the side
#   branches.
# - Side effects: the main vessel must stay one edge from end to end between the kept
#   branches; no `check_graph` problems.

# %%
PARENT_RADIUS, BRANCH_RADIUS, MID = 3, 2, 8
comb = Scene((17, 80, 136)).tube((MID, 40, 8), (MID, 40, 128), PARENT_RADIUS)
for x, direction, protrusion in [(24, (0, -1, 0), 0.5), (46, (0, 1, 0), 2),
                                 (68, (0, -1, -1), 2.5), (90, (0, 1, 0), 4.5),
                                 (112, (0, -1, 1), 6)]:
    comb.tubes.append(side_branch((MID, 40, x), direction, protrusion * PARENT_RADIUS,
                                  PARENT_RADIUS, BRANCH_RADIUS))
comb_sample = Sample(
    "comb", comb, "branches of 0.5-6 drawn radii",
    expected={"all": {"branch_points": 2, "leaves": 4}})
comb_results = report.sweep(comb_sample, ref.PruneSpurs, "reach", SPUR_VALUES,
                            annotate_leaves=True)

# %%
report.viewer(comb_sample, "3D elongated")

# %% [markdown]
# ## Short branches near a face
# A vessel (radius 3) along x at y = 9, so that its surface is 2 radii from the y = 0 face,
# with three short branches (radius 2) towards the face:
# - x = 24: perpendicular, cut by the face;
# - x = 48: perpendicular, ending 0.5 radius out of the parent (its label does not reach
#   the face);
# - x = 72: at 45°, cut by the face.
#
# **What to look for**
# - The two cut branches are kept at every `reach` (border exemption), their tips are
#   moved to the face and flagged `border=True` (magenta outline).
# - The branch that does not reach the face is removed whenever `PruneSpurs` runs.
# - Elongated: the z-spurs grown by the bumps near the face are still removed (they point
#   along z, not to the face).

# %%
near_face = Scene((17, 64, 96)).tube((MID, 9, 10), (MID, 9, 86), PARENT_RADIUS)
near_face.tube((MID, 9, 24), (MID, -4, 24), BRANCH_RADIUS)
near_face.tubes.append(side_branch((MID, 9, 48), (0, -1, 0), 0.5 * PARENT_RADIUS,
                                   PARENT_RADIUS, BRANCH_RADIUS))
near_face.tube((MID, 9, 66), (MID, -4, 79), BRANCH_RADIUS)
near_face_sample = Sample(
    "near_face", near_face, "short branches cut by the y = 0 face",
    expected={"all": {"branch_points": 2, "leaves": 4, "border_leaves": 2}})
near_face_results = report.sweep(near_face_sample, ref.PruneSpurs, "reach", SPUR_VALUES,
                                 annotate_leaves=True)

# %%
report.viewer(near_face_sample, "3D elongated")

# %% [markdown]
# ## Branches along z (3D only)
# A vessel (radius 3) along x in the middle of a deeper stack, with three branches
# (radius 2) leaving it upwards (the elongated variant is not padded in z, so that the first
# branch stays cut by the top face):
# - x = 24: vertical, cut by the top face;
# - x = 48: vertical, ending 2 radii above the parent surface (inside the stack);
# - x = 72: going up and sideways, protruding about 4.3 drawn radii in the image plane.
#
# **What to look for**
# - The branch cut by the top face is kept: its tip is near the top face (the thinning stops
#   the skeleton about a radius before it) and it reaches more than the spur reach out of its
#   parent along z, z counted over the label's elongation (vasynth E051). Elongated: the
#   branch's label rises only about 4 voxels above the parent's tall label, which is less
#   than a z-spur's reach over the elongation, so it is removed (a resolution limit; expected
#   counts set accordingly).
# - The vertical branch ending inside cannot be told from a z-spur: it is removed whenever
#   `PruneSpurs` runs (in the projection it is a blob on the vessel, with no tip).
# - The oblique branch has a tip in the projection and is kept by the projection guide.

# %%
DEEP_MID = 16
z_branches = Scene((33, 64, 96), pad_z=False)
z_branches.tube((DEEP_MID, 32, 10), (DEEP_MID, 32, 86), PARENT_RADIUS)
z_branches.tube((DEEP_MID, 32, 24), (40, 32, 24), BRANCH_RADIUS)
z_branches.tubes.append(side_branch((DEEP_MID, 32, 48), (1, 0, 0), 2 * PARENT_RADIUS,
                                    PARENT_RADIUS, BRANCH_RADIUS))
z_branches.tube((DEEP_MID, 32, 72), (DEEP_MID + 10, 32 - 14, 72), BRANCH_RADIUS)
z_branches_sample = Sample(
    "z_branches", z_branches, "branches leaving the vessel along z",
    expected={"all": {"branch_points": 2, "leaves": 4},
              "3D elongated": {"branch_points": 1, "leaves": 3}},
    only=("3D round", "3D elongated"))
z_branches_results = report.sweep(z_branches_sample, ref.PruneSpurs, "reach", SPUR_VALUES,
                                  annotate_leaves=True)

# %%
report.viewer(z_branches_sample, "3D round")

# %% [markdown]
# ## Vessel ends
# Three vessels (radius 3) along x. In the elongated variant, each has bumps on its top and
# bottom surfaces 2, 6 and 10 voxels from its left end, and none near its right end.
#
# **What to look for**
# - The tips sit at the vessel ends in XY and at the axis depth in XZ (`PlaceLeafTips`, 3D).
# - Elongated: without the tip placement, the thinning ends the skeleton on the tall end cap,
#   short of the end in XY or climbing along z, and a bump near the end pulls the tip into it
#   (a dive to the top or bottom of the label).

# %%
ends = Scene((17, 96, 112))
for y in (16, 48, 80):
    ends.tube((MID, y, 12), (MID, y, 100), PARENT_RADIUS)
ends.bumps = [(16, 12 + 2), (48, 12 + 6), (80, 12 + 10)]
ends_sample = Sample("vessel_ends", ends, "vessel ends with bumps 2-10 voxels away",
                     expected={"all": {"branch_points": 0, "leaves": 6}})
ends_results = report.sweep(ends_sample, ref.PruneSpurs, "reach", SPUR_VALUES)

# %% [markdown]
# The same with and without `PlaceLeafTips` (3D only), at the default reach.

# %%
ends_tips = report.compare(
    Sample("vessel_ends_tips", ends, "vessel ends, with and without PlaceLeafTips",
           expected={"all": {"branch_points": 0, "leaves": 6}}, only=("3D round", "3D elongated")),
    {"default": ref.default, "PlaceLeafTips off": lambda ndim: ref.default(ndim).without(ref.PlaceLeafTips)},
    expected_column="default")

# %%
report.viewer(ends_sample, "3D elongated")

# %% [markdown]
# ## Step trace
# Counts after each refine step that changed the graph (default refiner), for the elongated
# comb: which step removes the z-spurs, and whether a later step changes the result.

# %%
report.trace(comb_sample, "3D elongated")

# %%
report.finish()
