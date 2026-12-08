"""The energy guard that catches a compute device returning corrupt numbers.

The guard judges the energy AFTER minimisation. A bad energy before it means
clashing input co-ordinates - recoverable, and not the device's fault - so
those cases must pass. See _check_energy for why.
"""

import pytest

from dynabbind.simulate import _check_energy


class _FakePlatform:
    def getName(self):
        return "CUDA"

    def getPropertyValue(self, ctx, key):
        return "NVIDIA GeForce RTX 2080 Ti"


class _FakeCtx:
    def getPlatform(self):
        return _FakePlatform()


CTX = _FakeCtx()


def test_plausible_minimisation_passes():
    # observed on a healthy GPU: large negative, and minimisation lowers it
    _check_energy(CTX, 0, -301787.0, -965004.0)


@pytest.mark.parametrize(
    "e0,e1",
    [
        # t41: SER126 OG superposed on GLN132 NE2 gave +1.15e6 before
        # minimisation, which then settled to a healthy -1.81e6.
        (1153935.0, -1807650.0),
        (480179081.0, -370752.0),
        # t35: a hydroxyl hydrogen placed exactly on a neighbour's NE2 makes
        # the starting Coulomb term non-finite; minimisation still recovers.
        (float("nan"), -900000.0),
        (float("inf"), -1796805.0),
    ],
)
def test_clashing_input_structure_is_not_a_device_fault(e0, e1):
    """A bad starting energy with a healthy minimised one must not raise."""
    _check_energy(CTX, 3, e0, e1)


@pytest.mark.parametrize(
    "e0,e1",
    [
        (-460060.0, 778790.0),              # minimisation ended positive
        (-459859.0, 326259376.0),           # ... wildly positive
        (20913215218606.0, 1.19e16),        # garbage in, garbage out
        (560839.0, 2823593172.0),
        (-301787.0, -100000.0),             # minimisation raised the energy
        (-301787.0, float("inf")),          # ended non-finite
        (float("nan"), float("nan")),       # never recovered
    ],
)
def test_corrupt_energies_raise(e0, e1):
    with pytest.raises(RuntimeError, match="implausible energies"):
        _check_energy(CTX, 2, e0, e1)


def test_message_names_the_device():
    with pytest.raises(RuntimeError) as exc:
        _check_energy(CTX, 1, -1.0e5, 7.8e5)
    msg = str(exc.value)
    assert "CUDA" in msg and "2080" in msg and "--exclude" in msg


def test_message_survives_a_nonfinite_start():
    """Formatting a non-finite start must not itself blow up."""
    with pytest.raises(RuntimeError) as exc:
        _check_energy(CTX, 1, float("nan"), float("nan"))
    assert "non-finite ->" in str(exc.value)
