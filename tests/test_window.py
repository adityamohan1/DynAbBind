"""The analysed-time window: skip_ns at the front, max_ns at the back."""
import numpy as np
import pytest


def _window(time_ps, skip_ns, max_ns):
    """The selection load_replicas() builds, in isolation."""
    keep = time_ps >= time_ps[0] + skip_ns * 1000.0
    if max_ns:
        keep &= time_ps <= time_ps[0] + float(max_ns) * 1000.0
    return keep


T = np.arange(0, 100_001, 100.0)  # 100 ns at 100 ps, as the pipeline reports


def test_skip_only_runs_to_the_end():
    k = _window(T, 10, None)
    assert T[k][0] == 10_000 and T[k][-1] == 100_000


def test_max_ns_caps_the_window():
    k = _window(T, 10, 40)
    assert T[k][0] == 10_000 and T[k][-1] == 40_000


def test_unequal_replicas_give_equal_windows():
    # the whole point: a 100 ns and a 45 ns replica must contribute the same span
    long_, short = np.arange(0, 100_001, 100.0), np.arange(0, 45_001, 100.0)
    a, b = _window(long_, 10, 40), _window(short, 10, 40)
    assert a.sum() == b.sum()
    assert np.array_equal(long_[a], short[b])


def test_window_past_the_data_is_harmless():
    k = _window(np.arange(0, 25_001, 100.0), 10, 40)
    assert k.sum() > 2 and np.arange(0, 25_001, 100.0)[k][-1] == 25_000


def test_config_default_is_none():
    from dynabbind.config import DEFAULTS
    assert DEFAULTS["analysis"]["max_ns"] is None


@pytest.mark.parametrize("max_ns", [0, None])
def test_falsy_max_ns_means_no_cap(max_ns):
    assert _window(T, 10, max_ns)[-1]
