"""Reading images as ``Volume`` objects (docs/interface_design.md, section 5.1).

``read_image`` reads tif, oib, lsm and czi files. ``read_czi`` also reads the optics recorded in a
Zeiss CZI file into ``Volume.meta``:

- ``numerical_aperture``: the objective's;
- ``magnification``: the objective's nominal magnification;
- ``emission_wavelength_um``: the channel's emission wavelength;
- ``acquisition_mode``: the channel's, e.g. "StructuredIllumination" (Apotome) or
  "LaserScanningConfocalMicroscopy";
- ``channel``: the channel's name;
- ``path``.

The spacing is the one stored in the file. For Z that is the stage step, which is not the
distance in the sample when the mounting medium's refractive index differs from the
immersion's (e.g. an air objective into a medium of index about 1.4 moves the focus about 1.4 um
per um of stage). ``axial_correction`` is a factor on the Z distances of the measures (1: none),
e.g. 1.4 for that medium, or a correction for tissue shrinkage; the spacing itself stays the one
stored in the file, so the graph does not depend on it (``Volume.with_axial_correction``).
"""

from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from pyvane.volume import Volume


def read_image(path: str | Path, channel: int | str | None = None) -> Volume:
    """Reads a 2D image or a 3D stack (tif, tiff, oib, lsm, czi) with the pixel or voxel size
    from its metadata (unit size if the file has none; tif metadata are not standard and may be
    misread).

    Args:
        path: The file.
        channel: For a file with several channels, the channel's index (or, for czi, a part of
            its name, e.g. "488").
    """
    from pyvane.util import img_io
    path = Path(path)
    suffix = path.suffix.lower().lstrip(".")
    if suffix == "czi":
        return read_czi(path, channel)
    readers = {"tif": img_io.read_tiff, "tiff": img_io.read_tiff, "oib": img_io.read_oib, "lsm": img_io.read_lsm}
    if suffix not in readers:
        raise ValueError(f"cannot read '{suffix}' files; supported: tif, tiff, oib, lsm, czi")
    data, spacing = readers[suffix](path, True)
    data = np.squeeze(data)
    if channel is not None:
        data = data[channel]
    if data.ndim not in (2, 3):
        raise ValueError(f"{path.name}: {data.ndim} dimensions after choosing the channel; give `channel`")
    return Volume(data, tuple(spacing)[-data.ndim:], meta={"path": str(path)})


def read_czi(path: str | Path, channel: int | str | None = None, axial_correction: float = 1.0) -> Volume:
    """Reads a Zeiss CZI file with its spacing and optics (module docstring).

    Args:
        path: The file.
        channel: The channel's index or a part of its name (e.g. "488"); may be omitted when
            the file has one channel.
        axial_correction: A factor on the Z distances of the measures (module docstring).
    """
    import czifile
    path = Path(path)
    with czifile.CziFile(path) as czi:
        array = czi.asxarray()
        xml = czi.metadata()
    root = ElementTree.fromstring(xml)
    channels = root.findall(".//Information/Image/Dimensions/Channels/Channel")
    names = [c.get("Name", "") for c in channels]
    dims = list(array.dims)
    data = np.asarray(array)
    index = _channel_index(names, channel, path.name)
    if "C" in dims:
        data = np.take(data, index, axis=dims.index("C"))
        dims.remove("C")
    for axis in [d for d in dims if d not in ("Z", "Y", "X")]:
        if data.shape[dims.index(axis)] != 1:
            raise ValueError(f"{path.name}: axis {axis} has {data.shape[dims.index(axis)]} entries; "
                             "only single positions and time points are read")
        data = np.take(data, 0, axis=dims.index(axis))
        dims.remove(axis)
    data = np.transpose(data, [dims.index(d) for d in ("Z", "Y", "X") if d in dims])
    spacing = tuple(_distance_um(root, axis) for axis in ("Z", "Y", "X") if axis in dims)
    chosen = channels[index] if channels else None
    meta = {"path": str(path), "channel": names[index] if names else None,
            "emission_wavelength_um": _number(chosen, "EmissionWavelength", 1e-3),
            "acquisition_mode": _text(chosen, "AcquisitionMode"),
            **_objective(root)}
    vol = Volume(data, spacing, meta)
    return vol.with_axial_correction(axial_correction) if axial_correction != 1.0 and vol.ndim == 3 else vol


def _channel_index(names: list[str], channel, filename: str) -> int:
    if channel is None:
        if len(names) > 1:
            raise ValueError(f"{filename} has channels {names}; give `channel`")
        return 0
    if isinstance(channel, str):
        found = [i for i, name in enumerate(names) if channel in name]
        if len(found) != 1:
            raise ValueError(f"{filename}: channel '{channel}' matches {[names[i] for i in found]} of {names}")
        return found[0]
    return int(channel)


def _distance_um(root, axis: str) -> float:
    node = root.find(f".//Scaling/Items/Distance[@Id='{axis}']/Value")
    if node is None:
        raise ValueError(f"no {axis} spacing in the file's metadata")
    return float(node.text) * 1e6


def _text(node, tag: str):
    found = node.find(tag) if node is not None else None
    return found.text.strip() if found is not None and found.text else None


def _number(node, tag: str, scale: float = 1.0):
    text = _text(node, tag)
    return float(text) * scale if text else None


def _objective(root) -> dict:
    """The numerical aperture and magnification of the objective the image refers to."""
    ref = root.find(".//Information/Image/ObjectiveSettings/ObjectiveRef")
    objectives = root.findall(".//Information/Instrument/Objectives/Objective")
    chosen = next((o for o in objectives if ref is not None and o.get("Id") == ref.get("Id")),
                  objectives[0] if len(objectives) == 1 else None)
    return {"numerical_aperture": _number(chosen, "LensNA"),
            "magnification": _number(chosen, "NominalMagnification")}
