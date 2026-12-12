"""Settings evaluated for particular microscopes and objectives, kept as YAML files, and records of
the settings a run used, in the same format.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import networkx as nx
import numpy as np
import yaml

from pyvane.refinement import from_dict
from pyvane.segmentation import estimate_axial_sigma, local_threshold
from pyvane.volume import Volume

__all__ = ["PRESET_DIR", "load", "names", "save"]

# The directory of the presets shipped with pyvane
PRESET_DIR = Path(__file__).parent

# The sections of a preset that hold the arguments of a function
FUNCTION_SECTIONS = {"segmentation": local_threshold, "axial_blur": estimate_axial_sigma}
OTHER_KEYS = {"description", "unit", "ndim", "refinement"}


def names() -> list[str]:
    """The names of the presets shipped with pyvane, which ``load`` accepts."""
    return sorted(p.stem for p in PRESET_DIR.glob("*.yaml"))


def load(source: str | Path, unit: str | None = None) -> dict:
    """A preset: the settings of the pipeline for one kind of acquisition.

    pyvane's functions have no defaults for the settings that depend on the acquisition, such as
    the segmentation's threshold and the widths of its Gaussians in physical units. A preset holds
    them, in a dictionary with one section per function, whose keys are the function's arguments:

    - ``segmentation``: for ``pyvane.segmentation.local_threshold``, as
      ``local_threshold(vol, **preset["segmentation"])``;
    - ``axial_blur`` (3D): for ``pyvane.segmentation.estimate_axial_sigma``, as
      ``estimate_axial_sigma(vol, **preset["axial_blur"])``;
    - ``refinement`` (optional): a refiner, as ``Refiner.to_dict`` records it, for
      ``pyvane.refinement.from_dict``. A preset without one uses ``pyvane.refinement.default``.

    A preset also has a ``description`` (the acquisition, how the values were chosen, and how the
    stack is prepared), the ``unit`` of its physical settings and the number of dimensions of the
    data (``ndim``). The presets shipped with pyvane (``names``) are the settings evaluated on
    synthetic stacks built to match real acquisitions of mouse cortex (vasynth's logs); any YAML
    file of the same form, such as one written by ``save``, loads the same way. Each section is
    checked against its function when the preset is loaded, so that a misspelled or missing
    setting is reported then.

    Args:
        source: The name of a preset shipped with pyvane, or the path of a YAML file.
        unit: The unit of the data's spacing (``Volume.unit``). When given, a preset in another unit
            raises an error, since its physical settings would be misread.
    """
    path = PRESET_DIR / f"{source}.yaml" if str(source) in names() else Path(source)
    if not path.exists():
        raise ValueError(f"no preset named {source!r} (shipped presets: {', '.join(names())}) "
                         "and no such file")
    preset = yaml.safe_load(path.read_text())
    if not isinstance(preset, dict):
        raise ValueError(f"{path}: a preset is a mapping of sections")
    unknown = set(preset) - set(FUNCTION_SECTIONS) - OTHER_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown sections {sorted(unknown)}")
    for section, function in FUNCTION_SECTIONS.items():
        if section in preset:
            _check_arguments(path, section, preset[section], function)
    if "refinement" in preset:
        from_dict(preset["refinement"])
    if unit is not None and preset.get("unit") != unit:
        raise ValueError(f"{path}: the preset's settings are in {preset.get('unit')!r}, "
                         f"the data's spacing in {unit!r}")
    return preset


def save(path: str | Path, label: Volume | None = None, graph: nx.MultiGraph | None = None,
         description: str = "", axial_blur: dict | None = None) -> None:
    """Writes the settings of a run as a preset, a YAML file that ``load`` reads back.

    The segmentation's settings are read from the label (``metadata["segmentation"]``, which
    ``local_threshold`` writes), including the axial blur used for the sharpening, and the refiner
    from the graph (``graph.graph["refinement"]``, which ``Refiner.run`` writes). Loading the file
    and applying it to the same data repeats the run.

    Args:
        path: The file to write.
        label: The label made by ``pyvane.segmentation.local_threshold``.
        graph: The refined graph (``pyvane.extract`` or ``Refiner.run``).
        description: A description of the data and the run.
        axial_blur: The arguments with which ``estimate_axial_sigma`` was called, if it was.
    """
    if label is None and graph is None:
        raise ValueError("give the label, the graph or both")
    preset = {"description": description}
    if label is not None:
        preset.update(unit=label.unit, ndim=label.ndim)
        if "segmentation" in label.metadata:
            preset["segmentation"] = label.metadata["segmentation"]
    if graph is not None:
        preset.setdefault("unit", graph.graph.get("unit"))
        preset.setdefault("ndim", graph.graph.get("ndim"))
        if "refinement" in graph.graph:
            preset["refinement"] = graph.graph["refinement"]
    if axial_blur is not None:
        preset["axial_blur"] = axial_blur
    Path(path).write_text(yaml.safe_dump(_plain(preset), sort_keys=False))


def _check_arguments(path: Path, section: str, settings: dict, function) -> None:
    """Raises an error if ``settings`` has a key that is not an argument of ``function``, or lacks
    one of its required arguments.
    """
    if not isinstance(settings, dict):
        raise ValueError(f"{path}: section {section!r} is not a mapping")
    parameters = inspect.signature(function).parameters
    accepted = set(parameters) - {"vol", "spacing"}
    unknown = set(settings) - accepted
    required = {name for name, p in parameters.items() if p.default is p.empty and name != "vol"}
    missing = required - set(settings)
    if unknown or missing:
        raise ValueError(f"{path}: section {section!r} of {function.__name__}: "
                         f"unknown {sorted(unknown)}, missing {sorted(missing)}")


def _plain(value):
    """``value`` with tuples, numpy scalars and arrays turned into the plain types YAML writes."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
