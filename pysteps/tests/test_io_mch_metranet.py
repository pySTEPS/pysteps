# -*- coding: utf-8 -*-

from types import SimpleNamespace

import numpy as np

from pysteps.io import importers


def test_io_import_mch_metranet_fillna_dtype(monkeypatch):
    """
    The fillna and dtype arguments are applied. The metranet reader is replaced
    by a stub, so that the test runs without the metranet package.
    """
    data = np.zeros((640, 710))
    data[0, 0] = 2.5
    data[1, 1] = np.nan

    def read_file(filename, physic_value, verbose):
        return SimpleNamespace(data=data.copy())

    monkeypatch.setattr(importers, "METRANET_IMPORTED", True)
    monkeypatch.setattr(
        importers, "metranet", SimpleNamespace(read_file=read_file), raising=False
    )

    dataset = importers.import_mch_metranet(
        "RZC.bin", "RZC", "mm/h", 5.0, fillna=-1.0, dtype="float32"
    )

    precip = dataset[dataset.attrs["precip_var"]]
    assert precip.shape == (640, 710)
    assert precip.dtype == np.float32
    assert precip.attrs["units"] == "mm/h"
    assert precip.values[0, 0] == 2.5
    assert precip.values[1, 1] == -1.0
