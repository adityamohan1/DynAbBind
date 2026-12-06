import numpy as np
import pandas as pd

from dynabbind.contacts import control_set
from dynabbind.numbering import pretty_region, region_for
from dynabbind.qc import dockq


def test_imgt_cdr_boundaries():
    assert region_for(26, "H", "imgt") == "FR1"
    assert region_for(27, "H", "imgt") == "CDR1"
    assert region_for(38, "L", "imgt") == "CDR1"
    assert region_for(105, "H", "imgt") == "CDR3"
    assert region_for(117, "H", "imgt") == "CDR3"
    assert region_for(118, "H", "imgt") == "FR4"


def test_kabat_light_cdr3():
    assert region_for(89, "L", "kabat") == "CDR3"
    assert region_for(98, "L", "kabat") == "FR4"


def test_pretty_region():
    assert pretty_region("CDR3-H") == "CDR-H3"
    assert pretty_region("FR2-L") == "FR-L2"
    assert pretty_region("Ag") == "Ag"


def test_dockq_limits():
    assert np.isclose(dockq(1.0, 0.0, 0.0), 1.0)
    assert dockq(0.0, 20.0, 50.0) < 0.05
    # CAPRI 'medium' boundary is ~0.49
    assert 0.4 < dockq(0.5, 1.5, 5.0) < 0.7


def test_control_set_covers_fraction():
    s = pd.Series([0.9, 0.05, 0.03, 0.02], index=list("abcd"))
    assert list(control_set(s, 0.9)) == ["a"]
    assert list(control_set(s, 0.96)) == ["a", "b", "c"]
