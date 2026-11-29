"""insitu.naming (dataset-directory names) and the domain discovery built on it (insitu.launch)."""

import pytest

from insitu import naming
from insitu.launch import discover_domains, list_domain_dirs


@pytest.mark.parametrize(
    "name, expected",
    [
        ("skull", ("skull", None)),
        ("skull-4", ("skull", "4")),
        ("skull2K-64", ("skull2K", "64")),
        ("jht-T3", ("jht-T3", None)),  # a timestep is not a split count
        ("jht-T3-8", ("jht-T3", "8")),
        ("a-b-16", ("a-b", "16")),
        ("skull-old", ("skull-old", None)),
    ],
)
def test_split_name(name, expected):
    assert naming.split_name(name) == expected


@pytest.mark.parametrize(
    "name, base, expected",
    [
        ("skull-4", "skull", 4),
        ("skull-128", "skull", 128),
        ("skull", "skull", None),
        ("skull-x", "skull", None),
        ("skull2K-4", "skull", None),  # another resolution variant, not a split of "skull"
        ("skullcap-4", "skull", None),
        ("skull-4-8", "skull", None),
    ],
)
def test_split_count(name, base, expected):
    assert naming.split_count(name, base) == expected


@pytest.mark.parametrize("resolution, suffix", [(2048, "2K"), (4096, "4K"), (512, "512"), (8192, "8192")])
def test_resolution_suffix(resolution, suffix):
    assert naming.resolution_suffix(resolution) == suffix


@pytest.mark.parametrize(
    "name, expected",
    [("skull2K", ("skull", "2K")), ("skull4K", ("skull", "4K")), ("skull", ("skull", None)),
     ("skull2K-4", ("skull2K-4", None))],  # only a trailing suffix is stripped
)
def test_strip_resolution_suffix_defaults(name, expected):
    assert naming.strip_resolution_suffix(name) == expected


def test_strip_resolution_suffix_numeric_roundtrip():
    """A numeric (non-2K/4K) resolution directory is ``<base><pixels>``; resolution_suffix and
    strip_resolution_suffix are inverse when the caller passes that suffix."""
    for res in (512, 2048, 4096, 8192):
        suffix = naming.resolution_suffix(res)
        assert naming.strip_resolution_suffix(f"skull{suffix}", (suffix,)) == ("skull", suffix)
    assert naming.strip_resolution_suffix("skull512") == ("skull512", None)  # not a default suffix


@pytest.mark.parametrize(
    "name, expected",
    [("skull", "skull"), ("skull2K", "skull"), ("skull-4", "skull"), ("skull2K-4", "skull2K"),
     ("skull4K", "skull"), ("jht-T3-8", "jht-T3")],
)
def test_gt_base_name(name, expected):
    assert naming.gt_base_name(name) == expected


@pytest.mark.parametrize(
    "name, expected",
    [("jht-T3", "jht"), ("jht-T3-8", "jht"), ("jht-T12", "jht"), ("skull", "skull"), ("skull-4", "skull-4"),
     ("skull2K-T0-4", "skull2K")],
)
def test_strip_timestep(name, expected):
    assert naming.strip_timestep(name) == expected


@pytest.mark.parametrize(
    "name, expected",
    [("domain_0", 0), ("domain_7", 7), ("domain_10", 10), ("domain_", None), ("domain_1a", None),
     ("domain-1", None), ("xdomain_1", None), ("domain_1/", None), ("Domain_1", None)],
)
def test_domain_index(name, expected):
    assert naming.domain_index(name) == expected
    assert naming.is_domain_dir_name(name) is (expected is not None)


def test_list_domain_dirs_numeric_order(tmp_path):
    for i in (10, 2, 0, 1, 11, 3):
        (tmp_path / f"domain_{i}").mkdir()
    (tmp_path / "domain_x").mkdir()          # not domain_<digits>
    (tmp_path / "domain_5").write_text("")   # a file, not a directory
    (tmp_path / "other").mkdir()
    names = [p.name for p in list_domain_dirs(tmp_path)]
    assert names == ["domain_0", "domain_1", "domain_2", "domain_3", "domain_10", "domain_11"]
    assert [p.name for p in discover_domains(tmp_path)] == names


def test_list_domain_dirs_missing_root(tmp_path):
    assert list_domain_dirs(tmp_path / "nope") == []


def test_discover_domains_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_domains(tmp_path / "nope")
    (tmp_path / "domain_a").mkdir()
    with pytest.raises(RuntimeError, match="domain_"):
        discover_domains(tmp_path)


@pytest.mark.parametrize("name, expected", [("jht-T3", 3), ("jht-T03-8", 3), ("jht2K-T12-2", 12), ("skull", None),
                                            ("skull-4", None), ("a-T3b", None), ("x-T1-y", None)])
def test_timestep_index(name, expected):
    assert naming.timestep_index(name) == expected


@pytest.mark.parametrize("path, expected", [("data/skull-4/domain_0", True), ("domain_12", True),
                                            ("data/skull-4/extra", True), ("data/skull", False),
                                            ("data/jht-T3", False), ("runs/x/domain_a", False)])
def test_is_domain_path(path, expected):
    assert naming.is_domain_path(path) is expected


def test_views_variant_base(tmp_path):
    base = tmp_path / "skull"
    base.mkdir()
    (base / "data.vti").write_text("x")
    variant = tmp_path / "skull100"
    variant.mkdir()
    assert naming.views_variant_base(variant) is None                 # no data.vti
    (variant / "data.vti").symlink_to(base / "data.vti")
    assert naming.views_variant_base(variant) == base
    copy = tmp_path / "skull200"
    copy.mkdir()
    (copy / "data.vti").write_text("x")
    assert naming.views_variant_base(copy) is None                    # a real file, not a symlink
    other = tmp_path / "blobs512"
    other.mkdir()
    (other / "data.vti").symlink_to(base / "data.vti")
    assert naming.views_variant_base(other) is None                   # links to another dataset
    assert naming.views_variant_base(base) is None
