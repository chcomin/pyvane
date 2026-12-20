# %% [markdown]
# # Steps without a knob
#
# - Rings (`Refiner(keep_rings=...)`, default True): isolated loops are kept as a node
#   with a self-loop.
#
# The figures compare named settings.

# %%
import sys
from pathlib import Path

HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
sys.path[:0] = [str(HERE), str(HERE.parent)]

from dataclasses import replace  # noqa: E402

from labels import Sample, Scene  # noqa: E402
from report import Report  # noqa: E402

from pyvane import refinement as ref  # noqa: E402

report = Report("05_fixed_steps")
MID = 8

# %% [markdown]
# ## Isolated ring
# A ring (ring radius 12, radius 2) next to a straight vessel.
#
# **What to look for**
# - `keep_rings=True`: the ring is one node with a self-loop (a degree-2 node, diamond).
# - `keep_rings=False`: the ring is gone, the vessel is unchanged.

# %%
ring = Scene((17, 64, 112)).tube((MID, 52, 8), (MID, 52, 104), 2).ring((MID, 24, 56), 12, 2)
ring_sample = Sample("isolated_ring", ring, "a ring next to a vessel",
                     expected={"all": {"leaves": 2, "self_loops": 1}})
ring_results = report.compare(
    ring_sample, {"keep_rings=True (default)": ref.default,
                  "keep_rings=False": lambda ndim: replace(ref.default(ndim), keep_rings=False)},
    expected_column="keep_rings=True (default)")

# %%
report.finish()
