# %% [markdown]
# # SplitCrossings: vessels crossing in a 2D image
#
# In a 2D image (a plane or a projection), two vessels at different depths that cross look
# like a junction of four arms. Rule (`SplitCrossings(bend)`, 2D only,
# `graph.crossings.split_crossings`): a node of degree 4 or more, or a few junctions close to
# each other, whose arms pair into two nearly straight lines (each pair bending at most `bend`
# degrees) of similar widths, is replaced by two edges that pass through each other with no
# node (`crossing=True`). The crossing is then not counted as a branch point.
#
# An option in 2D (not in the default). Sweep: off (default), 20, 45, 70; the expected counts
# are those at 45. Split crossings are marked with a white X. 2D only: in a stack the two
# vessels are at different depths and do not touch.

# %%
import sys
from pathlib import Path

HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402
from labels import Sample, Scene  # noqa: E402
from pipeline import OFF  # noqa: E402
from report import Report  # noqa: E402

from pyvane import refinement as ref  # noqa: E402

report = Report("07_crossings")
BEND_VALUES = [OFF, 20.0, 45.0, 70.0]
MID = 8


def crossing(scene, center, angle_deg, half_length, radius):
    """Two straight vessels crossing at ``center`` (y, x), ``angle_deg`` apart, symmetric
    about the x axis."""
    half = np.radians(angle_deg) / 2
    for sign in (1, -1):
        dy, dx = sign * half_length * np.sin(half), half_length * np.cos(half)
        scene.tube((MID, center[0] - dy, center[1] - dx), (MID, center[0] + dy, center[1] + dx), radius)


def arms(scene, center, angles_deg, length, radius):
    """Vessels leaving ``center`` (y, x) at the given angles (a junction)."""
    for angle in np.radians(angles_deg):
        scene.tube((MID, *center), (MID, center[0] + length * np.sin(angle), center[1] + length * np.cos(angle)),
                   radius)


# %% [markdown]
# ## Crossings at 90 and 60 degrees
# Two crossings of vessels of radius 3.
#
# **What to look for**
# - From 20 on, both crossings are split: no branch point, four separate vessels.
# - The edges through the crossing are straight and follow the vessels.

# %%
crossings = Scene((17, 100, 220))
crossing(crossings, (50, 55), 90, 45, 3)
crossing(crossings, (50, 165), 60, 50, 3)
crossings_sample = Sample(
    "crossings_90_60", crossings, "crossings at 90 and 60 degrees",
    expected={"2D": {"splits": 2, "branch_points": 0, "leaves": 8, "components": 4}}, only=("2D",))
crossings_results = report.sweep(crossings_sample, ref.SplitCrossings, "max_bend", BEND_VALUES,
                                 expected_value=45.0)

# %% [markdown]
# ## Crossing at 30 degrees
# Two vessels of radius 3 crossing at 30 degrees: they overlap over a long stretch, and the
# thinning makes two junctions far apart (`02_junction_reach`).
#
# **What to look for**
# - Whether the two junctions are taken as one crossing; at such a small angle the rule may
#   leave them, which keeps two false branch points.

# %%
shallow = Scene((17, 80, 200))
crossing(shallow, (40, 100), 30, 90, 3)
shallow_sample = Sample("crossing_30", shallow, "a crossing at 30 degrees", only=("2D",))
shallow_results = report.sweep(shallow_sample, ref.SplitCrossings, "max_bend", BEND_VALUES,
                               expected_value=45.0)

# %% [markdown]
# ## Real junctions
# Three junctions of vessels of radius 3 that are not crossings:
# - a T (three arms);
# - a star of four arms at 0, 60, 120 and 240 degrees: any pairing of its arms bends 60 degrees
#   or more;
# - a Y: a vessel forking into two at 40 degrees.
#
# **What to look for**
# - Nothing is split at 20 or 45 (three branch points). At 70 the star may be split (its best
#   pairing bends 60 degrees): the side effect of a high `bend`.

# %%
junctions = Scene((17, 100, 340))     # the Y far enough from the star that BridgeGaps (2D default) does not join them
arms(junctions, (50, 50), [0, 90, 180], 40, 3)
arms(junctions, (50, 150), [0, 60, 120, 240], 40, 3)
arms(junctions, (50, 290), [180, -20, 20], 40, 3)
junctions_sample = Sample(
    "real_junctions", junctions, "a T, a four-arm star and a Y",
    expected={"2D": {"splits": 0, "branch_points": 3, "leaves": 10}}, only=("2D",))
junctions_results = report.sweep(junctions_sample, ref.SplitCrossings, "max_bend", BEND_VALUES,
                                 expected_value=45.0)

# %% [markdown]
# ## A thin vessel crossing a thick one
# A thin vessel (radius 2) crossing a thick one (radius 6) at 90 degrees.
#
# **What to look for**
# - The arms pair by width (thick with thick, thin with thin), so the crossing is split.
# - The same picture is a thin vessel branching off both sides of a thick one at the same
#   point: the rule cannot tell them apart, which is why it is an option.

# %%
thick = Scene((17, 100, 120))
thick.tube((MID, 50, 6), (MID, 50, 114), 6).tube((MID, 6, 60), (MID, 94, 60), 2)
thick_sample = Sample("thin_over_thick", thick, "a thin vessel crossing a thick one",
                      only=("2D",))
thick_results = report.sweep(thick_sample, ref.SplitCrossings, "max_bend", BEND_VALUES,
                             expected_value=45.0)

# %%
report.finish()
