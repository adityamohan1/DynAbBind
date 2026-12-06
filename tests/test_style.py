"""The shared visual language is a contract: these tests keep it from drifting."""
import matplotlib

matplotlib.use("Agg")

from dynabbind.plots import style as S  # noqa: E402


def _hex(c):
    return c.lower()


def test_palettes_have_eight_slots_and_known_names():
    for name, p in S.PALETTES.items():
        assert len(p["slots"]) == 8, name
        assert len(p["diverging"]) == 5, name


def test_family_hues_are_never_reused_for_non_family_roles():
    for pal in S.PALETTES:
        S.use_palette(pal)
        fam = {_hex(c) for f, c in S.FAMILY_COLOR.items() if f != "vdw"}
        others = (list(S.REPLICA_COLORS) + list(S.LEVY_COLOR.values()) + list(S.ENERGY_COLOR.values())
                  + list(S.REGION_COLOR.values()) + list(S.GROUP_COLOR.values()))
        assert not fam & {_hex(c) for c in others}, pal
    S.use_palette("npg")


def test_type_scale_follows_base_size():
    S.apply("Arial", 8.0, "npg")
    assert (S.FS_XS, S.FS_S, S.FS_M, S.FS_L, S.FS_PANEL) == (6.5, 7.0, 8.0, 9.0, 10.0)
    assert matplotlib.rcParams["pdf.fonttype"] == 42           # editable text
    assert matplotlib.rcParams["mathtext.fontset"] == "custom"  # no DejaVu fallback in ΔG etc.
    S.apply("Arial", 7.0, "npg")
    assert S.FS_M == 7.0


def test_replica_colors_fall_back_to_grey_for_many_replicas():
    few = S.replica_colors(["a", "b"])
    many = S.replica_colors([str(i) for i in range(8)])
    assert len(set(few.values())) == 2
    assert set(many.values()) == {S.NEUTRAL}
