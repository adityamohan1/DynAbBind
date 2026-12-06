"""The energy guard that catches a compute device returning corrupt numbers."""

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
        (-460060.0, 778790.0),              # minimisation ended positive
        (-459859.0, 326259376.0),           # ... wildly positive
        (20913215218606.0, 1.19e16),        # starting energy already garbage
        (560839.0, 2823593172.0),
        (480179081.0, -370752.0),           # positive start, negative end
        (-301787.0, -100000.0),             # minimisation raised the energy
        (float("nan"), -900000.0),
        (-301787.0, float("inf")),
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
