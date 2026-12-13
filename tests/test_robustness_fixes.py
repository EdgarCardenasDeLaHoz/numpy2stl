"""Regression tests: separate islands, NaN grids, and atomic writers."""
import numpy as np
import pytest
import trimesh

from numpy2stl import array_to_mesh, triangles_to_facets, write3MF, writeOBJ, writeSTL
from numpy2stl.io import write_parts_file


def _mesh(v, f):
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def test_two_islands_are_both_watertight():
    a = np.full((8, 14), -5.0)
    a[1:6, 1:5] = 10.0
    a[1:6, 8:13] = 12.0
    v, f = array_to_mesh(a, mask_val=0, floor_val=0)
    m = _mesh(v, f)
    parts = m.split(only_watertight=False)
    assert len(parts) == 2
    assert all(p.is_watertight for p in parts)
    assert m.is_watertight


def test_hole_inside_single_island_still_watertight():
    a = np.full((12, 12), 10.0)
    a[4:8, 4:8] = -5.0
    v, f = array_to_mesh(a, mask_val=0, floor_val=0)
    m = _mesh(v, f)
    assert m.is_watertight
    assert len(m.split(only_watertight=False)) == 1


def test_island_inside_a_hole_is_filled():
    a = np.full((17, 17), -5.0)
    a[1:16, 1:16] = 10.0
    a[4:13, 4:13] = -5.0
    a[7:10, 7:10] = 10.0
    v, f = array_to_mesh(a, mask_val=0, floor_val=0)
    m = _mesh(v, f)
    assert m.is_watertight
    assert len(m.split(only_watertight=False)) == 2


def test_nan_cell_still_meshes_valid_cells():
    a = np.full((8, 8), 5.0)
    a[0, 0] = np.nan
    v, f = array_to_mesh(a)
    assert len(f) > 0
    assert np.isfinite(v).all()
    assert _mesh(v, f).is_watertight


def test_all_nan_grid_raises():
    with pytest.raises(ValueError, match="NaN"):
        array_to_mesh(np.full((4, 4), np.nan))


def _facets():
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)
    return triangles_to_facets(tri)


def test_binary_stl_is_little_endian(tmp_path):
    p = tmp_path / "a.stl"
    writeSTL(_facets(), p)
    raw = p.read_bytes()
    assert int.from_bytes(raw[80:84], "little") == 1
    assert len(raw) == 84 + 50


def _models():
    return {"m": (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([[0, 1, 2]]))}


class _Part:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    faces = np.array([[0, 1, 2]])


def _boom(*a, **k):
    raise RuntimeError("boom")


CASES = {
    "stl": (lambda p: writeSTL(_facets(), p), "a.stl", "numpy2stl.io.writers._build_binary_stl"),
    "3mf": (lambda p: write3MF(p, _models()), "a.3mf", "numpy2stl.io.writers._rows"),
    "obj": (lambda p: writeOBJ(p, _models()), "a.obj", "numpy2stl.io.writers._rows"),
    "parts": (lambda p: write_parts_file({"x": _Part()}, p), "a.parts", "numpy2stl.io.parts.np.ascontiguousarray"),
}


@pytest.mark.parametrize("kind", sorted(CASES))
def test_failed_write_leaves_no_file(kind, tmp_path, monkeypatch):
    write, name, target = CASES[kind]
    path = tmp_path / name
    monkeypatch.setattr(target, _boom)
    with pytest.raises(RuntimeError):
        write(path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("kind", sorted(CASES))
def test_failed_write_keeps_existing_target(kind, tmp_path, monkeypatch):
    write, name, target = CASES[kind]
    path = tmp_path / name
    path.write_bytes(b"original")
    monkeypatch.setattr(target, _boom)
    with pytest.raises(RuntimeError):
        write(path)
    assert path.read_bytes() == b"original"
    assert [q.name for q in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize("kind", sorted(CASES))
def test_successful_write_replaces_target(kind, tmp_path):
    write, name, _ = CASES[kind]
    path = tmp_path / name
    path.write_bytes(b"original")
    write(path)
    assert path.read_bytes() != b"original"
    assert [q.name for q in tmp_path.iterdir()] == [name]
