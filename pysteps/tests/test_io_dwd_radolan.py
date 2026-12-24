# -*- coding: utf-8 -*-

import numpy as np
import pytest

from pysteps.io.importers import import_dwd_radolan

NROWS = NCOLS = 900


def _write_radolan(path, product, values, precision, interval):
    """
    Write a RADOLAN binary file with the header fields read by the importer.

    `values` are the raw values of the rows from north to south, as stored in
    the file: 8-bit integers for RX and WX, 16-bit integers otherwise.
    """
    header = (
        f"{product}041700100000625BY{values.nbytes:7d}VS 3SW   2.29.0"
        f"PR E-{precision:02d}INT{interval:4d}GP{NROWS:4d}x{NCOLS:4d}MS  0\x03"
    )
    dtype = "u1" if product in ("RX", "WX") else "<u2"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(values.astype(dtype).tobytes())


def test_io_import_dwd_radolan_ry(tmp_path):
    """Precipitation depths in 0.01 mm, with no-data flags."""
    values = np.zeros((NROWS, NCOLS), dtype=int)
    values[0, 0] = 150  # 1.5 mm
    values[10, 20] = 2**13 + 2500  # no data
    filename = tmp_path / "raa01-ry_10000-2506041700-dwd---bin"
    _write_radolan(filename, "RY", values, precision=2, interval=5)

    dataset = import_dwd_radolan(str(filename), "RY", dtype="float32")

    precip = dataset[dataset.attrs["precip_var"]]
    assert precip.shape == (NROWS, NCOLS)
    assert precip.dtype == np.float32
    assert precip.attrs["units"] == "mm"
    assert precip.attrs["accutime"] == 5.0
    assert "transform" not in precip.attrs
    assert dataset.attrs["institution"] == "Deutscher Wetterdienst"
    assert precip.values[0, 0] == pytest.approx(1.5 - 0.01)
    assert np.isnan(precip.values[10, 20])
    assert np.isnan(precip.values).sum() == 1


@pytest.mark.parametrize("product", ["RX", "WX"])
def test_io_import_dwd_radolan_reflectivity(tmp_path, product):
    """8-bit reflectivities, where values of 249 and above mean no data."""
    values = np.zeros((NROWS, NCOLS), dtype=int)
    values[0, 0] = 100  # 17.5 dBZ
    values[10, 20] = 250  # no data
    filename = tmp_path / f"raa01-{product.lower()}_10000-2506041700-dwd---bin"
    _write_radolan(filename, product, values, precision=0, interval=5)

    dataset = import_dwd_radolan(str(filename), product, fillna=-999.0)

    precip = dataset[dataset.attrs["precip_var"]]
    assert precip.shape == (NROWS, NCOLS)
    assert precip.attrs["units"] == "dBZ"
    assert precip.attrs["transform"] == "dB"
    assert precip.attrs["accutime"] == 5.0
    assert precip.values[0, 0] == pytest.approx(17.5)
    assert precip.values[10, 20] == -999.0
    assert not np.isnan(precip.values).any()
