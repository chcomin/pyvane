"""Runs the samples of a notebook, shows or saves their figures and collects their counts.

In a Jupyter kernel the figures are shown inline. Run as a script (``python 01_spur_reach.py``)
they are only written to ``output/<notebook>/``. In both cases ``Report.finish`` writes
``output/<notebook>/summary.csv`` with the counts of every graph and the comparison with the
expected counts of the samples.
"""

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from labels import Sample
from pipeline import (
    OFF,
    GraphResult,
    build_graph,
    knob_sweep,
    leaf_notes,
    step_of,
    trace_steps,
)
from plots import slice_viewer, sweep_figure

from pyvane import refinement as ref

OUTPUT_DIR = Path(__file__).parent / "output"


def in_notebook() -> bool:
    """Whether the code runs in a Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and "IPKernelApp" in shell.config


def _show(obj):
    """Displays an object in a notebook, or prints it in a script."""
    if in_notebook():
        from IPython.display import display
        display(obj)
    else:
        print(obj.to_string() if isinstance(obj, pd.DataFrame) else obj)


class Report:
    """The samples of one notebook, their figures and their counts.

    Args:
        notebook: Name of the notebook, used for the output directory.
    """

    def __init__(self, notebook: str):
        self.notebook = notebook
        self.out_dir = OUTPUT_DIR / notebook
        shutil.rmtree(self.out_dir, ignore_errors=True)     # no figures of older runs
        self.out_dir.mkdir(parents=True)
        self.rows = []
        # last results of each sample and variant, for the viewer
        self.results: dict[tuple[str, str], dict[str, GraphResult]] = {}

    def sweep(self, sample: Sample, step_class, knob: str | None, values,
              expected_value="default", annotate_border: bool = False,
              annotate_leaves: bool = False) -> dict[str, dict[str, GraphResult]]:
        """Graphs of every variant of a sample for several values of one step's knob
        (``pipeline.with_knob``; ``OFF`` leaves the step out), the other steps as in the
        default refiner of the variant's dimension. Variants of a dimension the step does not
        work in are skipped.

        The counts of the column of ``expected_value`` ("default": the value in the default
        refiner of that dimension, ``OFF`` if it has no such step) are compared with the
        expected counts of the sample. ``annotate_leaves`` annotates the leaves of the first
        column (``pipeline.leaf_notes``; meant for a first value ``OFF``, which keeps every
        leaf).

        Returns:
            {variant: {column name: GraphResult}}.
        """
        by_variant = {}
        for variant, label in sample.labels().items():
            if label.ndim not in step_class().supported_ndims:
                continue
            default = _knob_value(step_of(ref.default(label.ndim), step_class), knob)
            target = default if expected_value == "default" else expected_value
            sweep = knob_sweep(label, step_class, knob, values)
            columns = {self._column_name(step_class, knob, value, default): result
                       for value, result in sweep.items()}
            self._record(sample, variant, columns,
                         expected_column=self._column_name(step_class, knob, target, default)
                         if target in sweep else None)
            first = next(iter(columns))
            notes = None
            if annotate_leaves:
                reach = step_of(ref.default(label.ndim), ref.PruneSpurs).min_reach
                notes = {first: leaf_notes(columns[first], reach)}
            self._figure(sample, variant, columns, f"{step_class.__name__} sweep",
                         annotate_border, notes)
            by_variant[variant] = columns
        self._show_counts(sample.name)
        return by_variant

    def compare(self, sample: Sample, settings: dict, expected_column: str,
                annotate_border: bool = False) -> dict[str, dict[str, GraphResult]]:
        """Graphs of every variant of a sample for several named refiners.

        Args:
            sample: The sample.
            settings: {column name: function of the dimension returning a ``Refiner``}.
            expected_column: Column whose counts are compared with the expected ones.
            annotate_border: Write the ``border_fraction`` of the edges.

        Returns:
            {variant: {column name: GraphResult}}.
        """
        by_variant = {}
        for variant, label in sample.labels().items():
            skeleton = None
            columns = {}
            for name, make_refiner in settings.items():
                columns[name] = build_graph(label, skeleton, make_refiner(label.ndim))
                skeleton = columns[name].skeleton
            self._record(sample, variant, columns, expected_column)
            self._figure(sample, variant, columns, "", annotate_border)
            by_variant[variant] = columns
        self._show_counts(sample.name)
        return by_variant

    def trace(self, sample: Sample, variant: str, refiner: ref.Refiner | None = None) -> pd.DataFrame:
        """Table of the counts after each refine step that changed the graph (default refiner
        of the variant's dimension unless given)."""
        table = pd.DataFrame(trace_steps(sample.labels()[variant], refiner))
        table.to_csv(self.out_dir / f"{sample.name}_{_slug(variant)}_trace.csv", index=False)
        return table

    def viewer(self, sample: Sample, variant: str):
        """Interactive slice viewer of the last graphs of a sample variant (notebook only)."""
        if not in_notebook():
            return None
        return slice_viewer(self.results[(sample.name, variant)], f"{sample.name}, {variant}")

    def finish(self) -> pd.DataFrame:
        """Writes ``summary.csv`` and returns the rows whose counts differ from the expected
        ones."""
        table = pd.DataFrame(self.rows)
        table.to_csv(self.out_dir / "summary.csv", index=False)
        mismatches = table[table["expected_ok"] == False]   # noqa: E712 (None means no expectation)
        print(f"{len(table)} graphs, {table['expected_ok'].notna().sum()} with expected counts, "
              f"{len(mismatches)} mismatches; summary in {self.out_dir / 'summary.csv'}")
        return mismatches

    # -------------------------------------------------------------------------------- helpers

    @staticmethod
    def _column_name(step_class, knob: str | None, value, default) -> str:
        if value is OFF:
            name = f"{step_class.__name__} off"
        elif knob is None:
            name = step_class.__name__
        else:
            name = f"{knob} = {value:g}"
        return f"{name} (default)" if value == default else name

    def _record(self, sample: Sample, variant: str, columns: dict[str, GraphResult],
                expected_column: str | None):
        self.results[(sample.name, variant)] = columns
        expected = sample.expected_for(variant)
        for name, result in columns.items():
            row = {"sample": sample.name, "variant": variant, "graph": name, **result.counts,
                   "problems": len(result.problems), "expected": "", "expected_ok": None}
            if name == expected_column and expected:
                differences = {key: (value, result.counts[key])
                               for key, value in expected.items() if result.counts[key] != value}
                row["expected"] = " ".join(f"{key}={value}" for key, value in expected.items())
                row["expected_ok"] = not differences and not result.problems
            self.rows.append(row)

    def _figure(self, sample: Sample, variant: str, columns: dict[str, GraphResult],
                what: str, annotate_border: bool, notes: dict | None = None):
        title = f"{sample.name}, {variant}" + (f", {what}" if what else "")
        fig = sweep_figure(columns, title, annotate_border, notes)
        fig.savefig(self.out_dir / f"{sample.name}_{_slug(variant)}.png", dpi=110)
        if in_notebook():
            plt.show()
        else:
            plt.close(fig)

    def _show_counts(self, sample_name: str):
        table = pd.DataFrame([row for row in self.rows if row["sample"] == sample_name])
        columns = ["variant", "graph", "branch_points", "leaves", "border_leaves",
                   "multi_pairs", "self_loops", "components", "bridges", "splits", "skeleton_length_vox",
                   "problems", "expected", "expected_ok"]
        _show(table[columns].set_index(["variant", "graph"]))
        for variant_results in [self.results[key] for key in self.results
                                if key[0] == sample_name]:
            for name, result in variant_results.items():
                for problem in result.problems:
                    print(f"check_graph, {name}: {problem}")


def _knob_value(step, knob: str | None):
    """The value of ``knob`` in ``step``: ``OFF`` if the step is absent, True for a step
    without knob."""
    if step is None:
        return OFF
    return getattr(step, knob) if knob else True


def _slug(text: str) -> str:
    return text.replace(" ", "_").replace("(", "").replace(")", "")
