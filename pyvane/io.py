"""Reading microscope image files (tif, lsm, oib, czi) into ``Volume`` objects."""

from __future__ import annotations

import warnings
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from pyvane.volume import Volume

__all__ = ["read_czi", "read_image", "read_lsm", "read_oib", "read_tiff"]


def read_image(path: str | Path, channel: int | str | None = None) -> Volume:
    """Reads a 2D image or a 3D stack, with the reader of the file's format: ``read_tiff`` for tif
    and tiff files, ``read_lsm`` for lsm, ``read_oib`` for oib and ``read_czi`` for czi.

    The result holds one channel of the file and the voxel size in micrometres that the
    file stores. Its metadata records the file's path (``metadata["path"]``) and the unit of the
    spacing, "um" (``Volume.unit``); when the file stores no size, the spacing is 1 along every axis
    and the unit is None.

    Args:
        path: The file.
        channel: The channel to read from a file with several channels: its index, or for a czi
            file also a part of its name, such as "488".
    """
    path = Path(path)
    suffix = path.suffix.lower().lstrip(".")
    readers = {"tif": read_tiff, "tiff": read_tiff, "lsm": read_lsm, "oib": read_oib, "czi": read_czi}
    if suffix not in readers:
        raise ValueError(f"cannot read '{suffix}' files; supported: {', '.join(readers)}")
    return readers[suffix](path, channel)


def read_tiff(path: str | Path, channel: int | None = None) -> Volume:
    """Reads a TIFF file. The in-plane voxel size is taken from the tags ImageJ writes, and
    otherwise from the standard resolution tags. Programs store the voxel size in TIFF files in
    different ways, so check the spacing of the result: it may be misread, and when no size is found
    it is 1 along every axis and the unit is None.

    Args:
        path: The file.
        channel: For a file with several channels, the channel's index.
    """
    import tifffile
    path = Path(path)
    with tifffile.TiffFile(path) as tiff:
        data = tiff.asarray()
        spacing = _tiff_spacing(tiff)
    unit = None if spacing is None else "um"
    return _volume_of_channel(data, spacing or (1.0, 1.0, 1.0), channel, path, unit)


def read_lsm(path: str | Path, channel: int | None = None) -> Volume:
    """Reads a Zeiss LSM file with the voxel size stored in its scan information.

    Args:
        path: The file.
        channel: For a file with several channels, the channel's index.
    """
    import tifffile
    path = Path(path)
    with tifffile.TiffFile(path) as lsm:
        data = lsm.asarray(series=0)
        scan_info = lsm.pages[0].cz_lsm_scan_info
        xy = float(scan_info["line_spacing"])
        spacing = (float(scan_info["plane_spacing"]), xy, xy)
    return _volume_of_channel(data, spacing, channel, path)


def read_oib(path: str | Path, channel: int | None = None) -> Volume:
    """Reads an Olympus OIB file with its in-plane voxel size. The z spacing is not read from these
    files; it is set to 1 and a warning is issued, so set it by hand.

    Args:
        path: The file.
        channel: For a file with several channels, the channel's index.
    """
    import oiffile
    path = Path(path)
    oib = oiffile.OifFile(path)
    data = oib.asarray()
    info = oib.mainfile["Reference Image Parameter"]
    warnings.warn(f"{path.name}: the Z spacing is not read from oib files; it is set to 1")
    spacing = (1.0, float(info["HeightConvertValue"]), float(info["WidthConvertValue"]))
    return _volume_of_channel(data, spacing, channel, path)


def read_czi(path: str | Path, channel: int | str | None = None, axial_correction: float = 1.0) -> Volume:
    """Reads a Zeiss CZI file with its voxel size and what it records about the acquisition.

    Besides the path and the unit, ``Volume.metadata`` receives the objective's numerical aperture
    (``numerical_aperture``) and nominal magnification (``magnification``), the channel's name
    (``channel``), its emission wavelength in micrometres (``emission_wavelength_um``) and its
    acquisition mode (``acquisition_mode``, for example "StructuredIllumination" for an Apotome or
    "LaserScanningConfocalMicroscopy"). Files with several positions or time points are not
    supported.

    Args:
        path: The file.
        channel: The channel's index or a part of its name, such as "488". It can be left out when
            the file has a single channel.
        axial_correction: The factor by which the measures multiply distances along z
            (``Volume.with_axial_correction``); 1 means no correction.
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
    index = _czi_channel_index(names, channel, path.name)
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
    spacing = tuple(_czi_distance_um(root, axis) for axis in ("Z", "Y", "X") if axis in dims)
    chosen = channels[index] if channels else None
    metadata = {"path": str(path), "unit": "um", "channel": names[index] if names else None,
                "emission_wavelength_um": _xml_number(chosen, "EmissionWavelength", 1e-3),
                "acquisition_mode": _xml_text(chosen, "AcquisitionMode"),
                **_czi_objective(root)}
    vol = Volume(data, spacing, metadata)
    return vol.with_axial_correction(axial_correction) if axial_correction != 1.0 and vol.ndim == 3 else vol


# ----- helpers of the tif, lsm and oib readers ---------------------------------------------------

def _volume_of_channel(data: np.ndarray, spacing: tuple, channel: int | None, path: Path,
                       unit: str | None = "um") -> Volume:
    """The Volume of one channel of a file's array. Axes of length one are dropped; for a file
    with several channels, the channel is taken along the first remaining axis. The spacing
    keeps as many of its last values as the result has dimensions. ``unit`` is the unit of the
    spacing, None when the file stores no size.
    """
    data = np.squeeze(data)
    if channel is not None:
        data = data[channel]
    if data.ndim not in (2, 3):
        raise ValueError(f"{path.name}: {data.ndim} dimensions after choosing the channel; give `channel`")
    return Volume(data, tuple(spacing)[-data.ndim:], metadata={"path": str(path), "unit": unit})


def _tiff_spacing(tiff) -> tuple[float, float, float] | None:
    """The (z, y, x) spacing of a TIFF file. The z spacing comes from the ImageJ tag
    ``spacing``, and the in-plane voxel size from the values ``HeightConvertValue`` and
    ``WidthConvertValue`` that Olympus software writes in the ImageJ ``info`` tag. Without them,
    the in-plane voxel size is the inverse of the resolution tags. None when nothing can be read.
    """
    try:
        z = 1.0
        n_chars = 21
        try:
            imagej_tags = tiff.pages[0].imagej_tags
            if "spacing" in imagej_tags:
                z = imagej_tags["spacing"]
            if "info" in imagej_tags:
                info = imagej_tags["info"]
                k1 = info.find("HeightConvertValue")
                if k1 != -1:
                    text = info[k1 + n_chars:k1 + n_chars + 10]
                    y = float(text[:text.find("\n")])
                    k1 = info.find("WidthConvertValue")
                    text = info[k1 + n_chars - 1:k1 + n_chars + 10 - 1]
                    x = float(text[:text.find("\n")])
                else:
                    y, x = -1, -1
        except Exception as error:
            tags = tiff.pages[0].tags
            if "x_resolution" in tags:
                tag_x, tag_y = tags["x_resolution"].value, tags["y_resolution"].value
            elif "XResolution" in tags:
                tag_x, tag_y = tags["XResolution"].value, tags["YResolution"].value
            else:
                raise ValueError from error
            y = tag_y[1] / float(tag_y[0])
            x = tag_x[1] / float(tag_x[0])
    except Exception:
        return None
    return (z, y, x)


# ----- reading the metadata of czi files ---------------------------------------------------------

def _czi_channel_index(names: list[str], channel, filename: str) -> int:
    """The index of the channel chosen by ``channel`` (an index, or a part of one channel's
    name) among the channel ``names`` of a CZI file.
    """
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


def _czi_distance_um(root, axis: str) -> float:
    """The voxel size along ``axis`` ("Z", "Y" or "X") stored in a CZI file, in micrometres
    (the file stores metres).
    """
    node = root.find(f".//Scaling/Items/Distance[@Id='{axis}']/Value")
    if node is None:
        raise ValueError(f"no {axis} spacing in the file's metadata")
    return float(node.text) * 1e6


def _xml_text(node, tag: str):
    found = node.find(tag) if node is not None else None
    return found.text.strip() if found is not None and found.text else None


def _xml_number(node, tag: str, scale: float = 1.0):
    text = _xml_text(node, tag)
    return float(text) * scale if text else None


def _czi_objective(root) -> dict:
    """The numerical aperture and the nominal magnification of the objective used for the
    image, from a CZI file's metadata (None for a value the file does not record).
    """
    ref = root.find(".//Information/Image/ObjectiveSettings/ObjectiveRef")
    objectives = root.findall(".//Information/Instrument/Objectives/Objective")
    chosen = next((o for o in objectives if ref is not None and o.get("Id") == ref.get("Id")),
                  objectives[0] if len(objectives) == 1 else None)
    return {"numerical_aperture": _xml_number(chosen, "LensNA"),
            "magnification": _xml_number(chosen, "NominalMagnification")}
