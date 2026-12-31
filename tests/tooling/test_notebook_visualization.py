"""Tests for validated notebook visualization records."""

import json
import math
import operator
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import notebook_visualization as visualization_module
from notebook_visualization import (
    ReadmeFigureConfig,
    Visualization3D,
    load_spherical_hero,
    load_visualization_3d,
    render_readme_figure,
    scaled_axis_limits,
    select_readme_figure_geometry,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
REPO_ROOT = Path(__file__).resolve().parents[2]


def visualization_artifact() -> dict[str, Any]:
    """Return one tetrahedral generic visualization transport fixture."""
    vertex_ids = ["a", "b", "c", "d"]
    coordinates = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    return {
        "metadata": {
            "schema": "delaunay.simplicial_complex",
            "schema_version": 1,
            "dimension": 3,
        },
        "vertices": [{"id": vertex_id, "coordinates": point} for vertex_id, point in zip(vertex_ids, coordinates, strict=True)],
        "simplices": [{"id": "tet", "vertex_ids": vertex_ids}],
        "adjacency": [{"simplex_id": "tet", "facet_index": index, "neighbor_simplex_id": None} for index in range(4)],
    }


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        pytest.param(0.0, 8.0e307, id="automatic-padding-would-overflow"),
        pytest.param(1.0, math.nextafter(1.0, math.inf), id="adjacent-endpoints"),
    ],
)
def test_explicit_display_window_preserves_finite_endpoints(tmp_path: Path, lower: float, upper: float) -> None:
    path = tmp_path / "mesh.json"
    path.write_text(json.dumps(visualization_artifact()), encoding="utf-8")
    mesh = load_visualization_3d(path)
    coordinates = {key: (upper if key == "b" else lower, y, z) for key, (_, y, z) in mesh.coordinates.items()}
    limits = ((lower, upper), (0.0, 1.0), (0.0, 1.0))

    explicit = replace(mesh, coordinates=coordinates, display_window=limits)

    assert explicit.axis_limits == limits
    assert explicit.coordinates == coordinates


def test_hull_requires_matching_faces_and_exact_metadata(tmp_path: Path) -> None:
    path = tmp_path / "mesh.json"
    path.write_text(json.dumps(visualization_artifact()), encoding="utf-8")
    mesh = load_visualization_3d(path)
    faces = [{"coordinates": [list(mesh.coordinates[key]) for key in reversed(face)]} for face in mesh.boundary_faces]
    hull = {"schema": "delaunay.convex_hull", "schema_version": 1, "dimension": 3, "vertex_count": 4, "simplex_count": 1, "facet_count": 4, "facets": faces}
    assert len(visualization_module.convex_hull_facets(hull, mesh)) == 4
    for field, value in (("dimension", 3.0), ("schema_version", 2), ("vertex_count", 5), ("simplex_count", True), ("facet_count", 0)):
        with pytest.raises((TypeError, ValueError)):
            visualization_module.convex_hull_facets({**hull, field: value}, mesh)
    with pytest.raises(ValueError, match="boundary"):
        visualization_module.convex_hull_facets({**hull, "facets": [faces[0]] * 4}, mesh)


@pytest.mark.parametrize(("field", "value"), [("vertex_count", 3), ("simplex_count", True)])
def test_visualization_counts_must_match(tmp_path: Path, field: str, value: int) -> None:
    data = visualization_artifact()
    data["metadata"][field] = value
    path = tmp_path / "mesh.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises((ValueError, TypeError), match=field):
        load_visualization_3d(path)


def test_capped_geometry_retains_both_cloud_extremes() -> None:
    points = list(range(-10, 11))
    assert visualization_module.evenly_spaced(points, 3) == [-10, 0, 10]
    uncapped = visualization_module.evenly_spaced(points, len(points))
    assert uncapped == points
    assert uncapped is not points


def test_centroid_survives_cancellation_and_overflow() -> None:
    for x, y, z in ((1e100, -1e100, 3e-250), (1e308, 1e308, 1e308)):
        center = visualization_module.polygon_centroid(((x, 0.0, 0.0), (y, 1.0, 0.0), (z, 0.0, 1.0)))
        expected = float((Fraction(x) + Fraction(y) + Fraction(z)) / 3)
        assert math.isclose(center[0], expected, rel_tol=1e-15, abs_tol=0.0)


def spherical_hero_artifact() -> dict[str, Any]:
    """Return one octahedral spherical triangulation transport fixture."""
    return {
        "schema": "delaunay.spherical_hero",
        "schema_version": 1,
        "intrinsic_dimension": 2,
        "ambient_dimension": 3,
        "vertices": [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        "simplices": [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
    }


def write_spherical_hero(path: Path, artifact: dict[str, Any] | None = None) -> None:
    """Write one spherical hero fixture for parser tests."""
    path.write_text(json.dumps(spherical_hero_artifact() if artifact is None else artifact), encoding="utf-8")


def readme_visualization(*, reverse_edges: bool = False) -> Visualization3D:
    """Return two tetrahedra with one deterministic internal cutaway face."""
    coordinates = {
        "a": (0.10, 0.10, 0.10),
        "b": (0.35, 0.30, 0.30),
        "c": (0.55, 0.30, 0.40),
        "d": (0.45, 0.60, 0.50),
        "e": (0.90, 0.90, 0.90),
    }
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("b", "d"), ("d", "e")]
    if reverse_edges:
        edges.reverse()
    return Visualization3D(
        metadata={"schema": "fixture"},
        coordinates=coordinates,
        simplices={"left": ("a", "b", "c", "d"), "right": ("e", "b", "c", "d")},
        neighbors={"left": ("right", None, None, None), "right": ("left", None, None, None)},
        edges=edges,
        boundary_faces=[("a", "b", "c"), ("a", "b", "d"), ("a", "c", "d"), ("b", "c", "e"), ("b", "d", "e"), ("c", "d", "e")],
        display_window=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    )


def readme_config() -> ReadmeFigureConfig:
    """Return small valid README rendering limits."""
    return ReadmeFigureConfig(
        internal_face_limit=10,
        edge_limit=10,
        point_limit=10,
        axis_scale=0.3,
        transparent=True,
    )


def test_rounded_edge_ties_are_independent_of_input_order(tmp_path: Path) -> None:
    data = visualization_artifact()
    for vertex, point in zip(data["vertices"], ([1, 0, 0], [1 + 2**-52, 0, 0], [1, 1, 0], [1, 0, 1]), strict=True):
        vertex["coordinates"] = point
    path = tmp_path / "ties.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    mesh = load_visualization_3d(path)
    edges = [("a", "c"), ("b", "c")]
    config = replace(readme_config(), edge_limit=1)
    forward = select_readme_figure_geometry(replace(mesh, edges=edges), [], config)
    reverse = select_readme_figure_geometry(replace(mesh, edges=edges[::-1]), [], config)
    assert len(forward.cutaway_edges) == 1
    assert forward == reverse


def test_small_unit_change_preserves_cutaway_and_extent(tmp_path: Path) -> None:
    data = visualization_artifact()
    path = tmp_path / "units.json"
    selections = []
    for scale in (1.0, 1.0e-9):
        for vertex in data["vertices"]:
            vertex["coordinates"] = [scale * value for value in vertex["coordinates"]]
        path.write_text(json.dumps(data), encoding="utf-8")
        mesh = load_visualization_3d(path)
        lower, upper = mesh.axis_limits[0]
        assert scale / (upper - lower) == pytest.approx(1 / 2.36)
        selected = select_readme_figure_geometry(mesh, [], readme_config())
        selections.append({tuple(tuple(x / scale for x in point) for point in edge) for edge in selected.cutaway_edges})
    assert selections[0] == selections[1]


def test_replacement_validates_finite_points_and_refreshes_limits(tmp_path: Path) -> None:
    path = tmp_path / "mesh.json"
    path.write_text(json.dumps(visualization_artifact()), encoding="utf-8")
    mesh = load_visualization_3d(path)
    with pytest.raises(ValueError, match="finite"):
        replace(mesh, coordinates={**mesh.coordinates, "a": (math.nan, 0.0, 0.0)})
    moved = replace(mesh, coordinates={**mesh.coordinates, "a": (-10.0, 0.0, 0.0)})
    assert moved.axis_limits == visualization_module.coordinate_axis_limits(list(moved.coordinates.values()))


def test_spherical_hero_rejects_duplicate_positive_rays(tmp_path: Path) -> None:
    data = spherical_hero_artifact()
    path = tmp_path / "sphere.json"
    write_spherical_hero(path, data)
    load_spherical_hero(path, expected_vertex_count=6)
    data["vertices"][1] = [1 - 2**-44, 0.0, 0.0]
    write_spherical_hero(path, data)
    with pytest.raises(ValueError, match="distinct"):
        load_spherical_hero(path, expected_vertex_count=6)


def test_replacement_preserves_boundary_invariants() -> None:
    mesh = readme_visualization()
    with pytest.raises(ValueError, match="itself"):
        replace(mesh, neighbors={**mesh.neighbors, "left": ("left", None, None, None)})
    with pytest.raises(ValueError, match="boundary faces"):
        replace(mesh, boundary_faces=[])


def test_great_circle_hero_faces_are_rejected(tmp_path: Path) -> None:
    data = spherical_hero_artifact()
    data["vertices"] = data["vertices"][:4]
    data["simplices"] = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]
    path = tmp_path / "sphere.json"
    write_spherical_hero(path, data)
    with pytest.raises(ValueError, match="great circle"):
        load_spherical_hero(path, expected_vertex_count=4)


def test_large_offset_axes_preserve_unit_length() -> None:
    x = float(2**53)
    limits = visualization_module.coordinate_axis_limits([(x, 0.0, 0.0), (x + 2.0, 0.0, 0.0), (x, 1.0, 0.0), (x, 0.0, 1.0)])
    aspect = visualization_module.display_aspect(limits)
    units = [length / (upper - lower) for length, (lower, upper) in zip(aspect, limits, strict=True)]
    assert units == pytest.approx([units[0]] * 3)


def test_tiny_point_cloud_with_a_constant_offset_axis() -> None:
    points = {"a": (1.0, 0.0, 0.0), "b": (1.0, 1e-20, 1e-20)}
    mesh = Visualization3D({}, points, {}, {}, [], [])
    lower, upper = mesh.axis_limits[0]
    assert lower < 1.0 < upper
    for low, high in mesh.axis_limits[1:]:
        assert high - low == pytest.approx(2.36e-20, abs=0.0, rel=1e-14)
    local, _ = visualization_module.plot_geometry(mesh)
    assert local.coordinates["a"][1] < local.coordinates["b"][1]


def test_explicit_window_rejects_unrepresentable_normalized_span() -> None:
    window = ((0.0, 1e200), (0.0, 1e-200), (0.0, 1.0))
    with pytest.raises(ValueError, match=r"normalized display.*axis y"):
        Visualization3D({}, {"a": (0.0, 0.0, 0.0)}, {}, {}, [], [], display_window=window)


def test_plot_geometry_preserves_thin_tetrahedron(tmp_path: Path) -> None:
    artifact = visualization_artifact()
    artifact["vertices"][1]["coordinates"][0] = 1e-20
    path = tmp_path / "thin.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    mesh = load_visualization_3d(path)
    local, _ = visualization_module.plot_geometry(mesh)
    assert len(set(local.coordinates.values())) == 4
    a, b, c, d = (local.coordinates[key] for key in "abcd")
    volume = (b[0] - a[0]) * (c[1] - a[1]) * (d[2] - a[2]) / 6
    width = mesh.axis_limits[0][1] - mesh.axis_limits[0][0]
    assert volume == pytest.approx(1e-20 / (6 * width**3), abs=0.0, rel=1e-14)


def test_plot_geometry_rejects_off_center_edge_collapse(tmp_path: Path) -> None:
    """The short edge is representable in the source but rounds to a single display point."""
    artifact = visualization_artifact()
    artifact["vertices"][1]["coordinates"] = [1e-20, 0.0, 0.0]
    artifact["vertices"][2]["coordinates"] = [1.0, 1.0, 0.0]
    path = tmp_path / "off-center.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    mesh = load_visualization_3d(path)
    assert len(set(mesh.coordinates.values())) == 4
    with pytest.raises(ValueError, match=r"tetrahedron 'tet'.*'a'.*'b'.*display"):
        visualization_module.plot_geometry(mesh)


def test_plot_geometry_preserves_mesh_and_hull_alignment_before_zoom() -> None:
    """Exercise asymmetric display spans without requiring the plotting extra."""
    x = float(2**53)
    points = {"a": (x - 2, 0.0, 0.0), "b": (x, 0.0, 0.0), "c": (x, 1.0, 0.0), "d": (x, 0.0, 1.0), "e": (x + 2, 0.0, 0.0)}
    window = ((x - 4, x + 4), (-2.0, 2.0), (-2.0, 2.0))
    mesh = replace(readme_visualization(), coordinates=points, display_window=window)
    shifted, hull = visualization_module.plot_geometry(mesh, [(points["a"], points["c"], points["d"])])
    assert shifted.axis_limits == ((-0.5, 0.5), (-0.25, 0.25), (-0.25, 0.25))
    assert hull == [(shifted.coordinates["a"], shifted.coordinates["c"], shifted.coordinates["d"])]
    assert hull[0] == ((-0.25, 0.0, 0.0), (0.0, 0.125, 0.0), (0.0, 0.0, 0.125))
    assert mesh.coordinates == points
    assert mesh.axis_limits == window


def test_readme_large_offset_preserves_rendered_unit_length(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspect the limits Matplotlib actually applies to both panels."""
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    figure = pytest.importorskip("matplotlib.figure").Figure()
    pytest.importorskip("matplotlib.backends.backend_agg").FigureCanvasAgg(figure)
    mplot3d = pytest.importorskip("mpl_toolkits.mplot3d")
    np = pytest.importorskip("numpy")
    pyplot = visualization_module._readme_plotting_backend().pyplot
    monkeypatch.setattr(pyplot, "figure", lambda **_kwargs: figure)
    monkeypatch.setattr(pyplot, "show", lambda: None)

    x = float(2**53)
    data = visualization_artifact()
    for vertex, point in zip(data["vertices"], ([x, 0, 0], [x + 2, 0, 0], [x, 1, 0], [x, 0, 1]), strict=True):
        vertex["coordinates"] = point
    path = tmp_path / "offset.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    mesh = load_visualization_3d(path)
    a, b, c, d = (mesh.coordinates[key] for key in "abcd")
    facets = [(a, b, c), (a, b, d), (a, c, d), (b, c, d)]
    render_readme_figure(mesh, facets, tmp_path / "offset.png", replace(readme_config(), axis_scale=1.0))

    assert len(figure.axes) == 2
    for axis in figure.axes:
        assert isinstance(axis, mplot3d.Axes3D)
        limits = (axis.get_xlim(), axis.get_ylim(), axis.get_zlim())
        aspect = np.asarray(axis.get_box_aspect())
        units = [length / (high - low) for length, (low, high) in zip(aspect, limits, strict=True)]
        assert units == pytest.approx([units[0]] * 3, abs=0.0)
        # The projected sites must also stay inside the visible panel.
        projected = np.asarray(axis.collections[-1].get_offsets())
        assert len(projected) == 4
        assert len({tuple(point) for point in projected}) == 4
        assert all(axis.bbox.contains(*axis.transData.transform(point)) for point in projected)


def test_visualization_copies_and_freezes_geometry_and_nested_metadata() -> None:
    original = readme_visualization()
    coordinates = dict(original.coordinates)
    metadata: dict[str, Any] = {"labels": ["validated"]}
    edges = list(original.edges)
    artifact = replace(original, coordinates=coordinates, metadata=metadata, edges=edges)
    coordinates.clear()
    metadata["labels"].append("changed")
    edges.clear()
    assert artifact.coordinates == original.coordinates
    assert artifact.edges == original.edges
    assert artifact.metadata["labels"] == ("validated",)
    assert visualization_module.unique_edges(artifact.simplices) == [
        ("a", "b"),
        ("a", "c"),
        ("a", "d"),
        ("b", "c"),
        ("b", "d"),
        ("b", "e"),
        ("c", "d"),
        ("c", "e"),
        ("d", "e"),
    ]
    for mapping in (artifact.coordinates, artifact.simplices, artifact.neighbors, artifact.metadata):
        with pytest.raises(TypeError):
            operator.setitem(cast("dict[str, Any]", mapping), "invalid", None)
    with pytest.raises(TypeError):
        operator.setitem(cast("list[tuple[str, str]]", artifact.edges), 0, ("missing", "vertices"))
    with pytest.raises(TypeError):
        operator.setitem(cast("list[tuple[str, str, str]]", artifact.boundary_faces), 0, ("missing", "vertices", "face"))
    selected = select_readme_figure_geometry(artifact, hull_facets(), readme_config())
    assert selected.total_edges == len(original.edges)


def hull_facets() -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]:
    """Return two deliberately unsorted convex-hull triangles."""
    return [
        ((0.5, 0.5, 1.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (0.5, 0.5, 1.0)),
    ]


class FakeReadmeAxis:
    """Minimal 3D-axis seam for render-output behavior tests."""

    def set_facecolor(self, _color: str) -> None: ...

    def set_axis_off(self) -> None: ...

    def set_xlim(self, *_limits: float) -> None: ...

    def set_ylim(self, *_limits: float) -> None: ...

    def set_zlim(self, *_limits: float) -> None: ...

    def set_box_aspect(self, _aspect: tuple[float, float, float]) -> None: ...

    def set_proj_type(self, _projection: str) -> None: ...

    def view_init(self, *, elev: float, azim: float) -> None:
        assert (elev, azim) == (20.0, 37.0)

    def add_collection3d(self, _collection: object) -> None: ...

    def scatter(self, *_coordinates: list[float], **_kwargs: object) -> None: ...


class FakeReadmeFigure:
    """Minimal figure seam that records deterministic PNG output."""

    def __init__(self) -> None:
        """Create an empty two-axis figure."""
        self.axes: list[FakeReadmeAxis] = []

    def add_subplot(self, *_args: int, **_kwargs: str) -> FakeReadmeAxis:
        axis = FakeReadmeAxis()
        self.axes.append(axis)
        return axis

    def subplots_adjust(self, **_kwargs: float) -> None: ...

    @staticmethod
    def get_facecolor() -> str:
        return "none"

    @staticmethod
    def savefig(path: Path, **_kwargs: object) -> None:
        path.write_bytes(PNG_SIGNATURE + b"readme")


class FakeReadmePyplot:
    """Minimal pyplot seam for testing renderer publication behavior."""

    def __init__(self) -> None:
        """Create one figure and empty display-state flags."""
        self.figure_value = FakeReadmeFigure()
        self.shown = False
        self.closed = False

    def figure(self, **_kwargs: object) -> FakeReadmeFigure:
        return self.figure_value

    @staticmethod
    def get_cmap(_name: str) -> Any:
        return lambda index: (float(index), 0.0, 0.0, 1.0)

    def show(self) -> None:
        self.shown = True

    def close(self, figure: FakeReadmeFigure) -> None:
        assert figure is self.figure_value
        self.closed = True


def test_readme_geometry_selection_is_deterministic_across_input_order() -> None:
    """Selection depends on coordinates, not mapping or edge iteration order."""
    facets = hull_facets()

    forward = select_readme_figure_geometry(readme_visualization(), facets, readme_config())
    reversed_inputs = select_readme_figure_geometry(readme_visualization(reverse_edges=True), list(reversed(facets)), readme_config())

    assert reversed_inputs == forward
    assert forward.total_internal_faces == 1
    assert len(forward.cutaway_polygons) == 1
    assert forward.total_edges == 5


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_centroids_and_midpoints_remain_finite_at_float_limit(sign: float) -> None:
    """Convex averages stay finite, including cancellation and zero axes."""
    largest = sign * float.fromhex("0x1.fffffffffffffp+1023")
    points = ((largest, largest, 0.0), (largest, -largest, 0.0), (largest, 0.0, 0.0))
    coordinates = dict(zip(("a", "b", "c"), points, strict=True))
    expected = (largest, 0.0, 0.0)

    assert visualization_module.polygon_centroid(points) == expected
    assert visualization_module.face_centroid(("a", "b", "c"), coordinates) == expected
    assert visualization_module._edge_midpoint(("a", "b"), coordinates) == expected


def test_readme_cutaway_preserves_geometry_at_large_finite_coordinates() -> None:
    """An affine translation must not drop faces/edges or scramble hull order."""
    original = readme_visualization()

    def large_point(point: tuple[float, float, float]) -> tuple[float, float, float]:
        return (1.0e308 + point[0] * 1.0e307, 1.0e308 + point[1] * 1.0e307, 1.0e308 + point[2] * 1.0e307)

    coordinates = {name: large_point(point) for name, point in original.coordinates.items()}
    limits = ((1.0e308, 1.1e308), (1.0e308, 1.1e308), (1.0e308, 1.1e308))
    artifact = replace(original, coordinates=coordinates, display_window=limits)
    facets = [(large_point(facet[0]), large_point(facet[1]), large_point(facet[2])) for facet in hull_facets()]

    selected = select_readme_figure_geometry(artifact, facets, readme_config())

    # The shared b/c/d face has normalized centroid (0.45, 0.40, 0.40).
    assert selected.cutaway_polygons == ((coordinates["b"], coordinates["c"], coordinates["d"]),)
    # a/b has midpoint x=0.225 outside the cutaway; these four are inside.
    expected_edges = (("b", "c"), ("c", "d"), ("b", "d"), ("d", "e"))
    assert set(selected.cutaway_edges) == {(coordinates[left], coordinates[right]) for left, right in expected_edges}
    # The second hull facet's x centroid is 1/6, versus 1/2 for the first.
    assert selected.hull_polygons == (facets[1], facets[0])
    assert visualization_module.face_centroid(("b", "c", "d"), coordinates) == pytest.approx((1.045e308, 1.04e308, 1.04e308))
    assert visualization_module._edge_midpoint(("b", "c"), coordinates) == pytest.approx((1.045e308, 1.03e308, 1.035e308))


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("internal_face_limit", 0, ValueError),
        ("edge_limit", True, ValueError),
        ("point_limit", -1, ValueError),
        ("axis_scale", float("nan"), ValueError),
        ("axis_scale", True, TypeError),
        ("transparent", 1, TypeError),
    ],
)
def test_readme_figure_config_rejects_invalid_contract(field: str, value: object, error: type[Exception]) -> None:
    """Reusable renderer limits fail before geometry selection or plotting."""
    values: dict[str, Any] = {
        "internal_face_limit": 10,
        "edge_limit": 10,
        "point_limit": 10,
        "axis_scale": 0.3,
        "transparent": True,
    }
    values[field] = value

    with pytest.raises(error):
        ReadmeFigureConfig(**values)


def test_mesh_json_rejects_duplicate_keys_and_unrepresentable_integers(tmp_path: Path) -> None:
    path = tmp_path / "mesh.json"
    path.write_text('{"mesh":{"topology_kind":"Toroidal","topology_kind":"Euclidean"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON field 'topology_kind'"):
        visualization_module.load_json_object(path)
    with pytest.raises(ValueError, match=r"vertex\.x exceeds"):
        visualization_module.finite_coordinate(10**400, "vertex.x")


def test_render_readme_figure_writes_png_and_reports_complete_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rendering saves one output and reports both selected and total geometry."""
    pyplot = FakeReadmePyplot()
    backend = SimpleNamespace(
        pyplot=pyplot,
        line_collection_3d=lambda *args, **kwargs: (args, kwargs),
        polygon_collection_3d=lambda *args, **kwargs: (args, kwargs),
    )
    monkeypatch.setattr(visualization_module, "_readme_plotting_backend", lambda: backend)
    output_path = tmp_path / "nested" / "readme.png"

    result = render_readme_figure(readme_visualization(), hull_facets(), output_path, readme_config())

    assert output_path.read_bytes().startswith(PNG_SIGNATURE)
    assert result.output_path == output_path
    assert (result.hull_facets, result.boundary_triangles) == (2, 6)
    assert (result.internal_faces_drawn, result.total_internal_faces) == (1, 1)
    assert result.cutaway_edges_drawn <= result.total_edges == 5
    assert result.points_drawn == 5
    assert pyplot.shown
    assert pyplot.closed

    def fail_save(*_args: object, **_kwargs: object) -> None:
        msg = "injected save failure"
        raise OSError(msg)

    pyplot.closed = False
    monkeypatch.setattr(pyplot.figure_value, "savefig", fail_save)
    with pytest.raises(OSError, match="injected save failure"):
        render_readme_figure(readme_visualization(), hull_facets(), output_path, readme_config())
    assert pyplot.closed

    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    pyplot.closed = False
    monkeypatch.setattr(pyplot.figure_value, "add_subplot", interrupt)
    with pytest.raises(KeyboardInterrupt):
        render_readme_figure(readme_visualization(), hull_facets(), output_path, readme_config())
    assert pyplot.closed


def test_quickstart_retains_its_own_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Interleave two real cell sequences with equal counts, replacing only CLI generation."""
    pytest.importorskip("matplotlib")
    path = REPO_ROOT / "notebooks/00_quickstart.ipynb"
    cells = {cell["id"]: "".join(cell["source"]) for cell in json.loads(path.read_bytes())["cells"]}
    monkeypatch.chdir(tmp_path)
    for manifest in ("Cargo.toml", "pyproject.toml"):
        (tmp_path / manifest).touch()
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("DELAUNAY_QUICKSTART_VERTICES", "4")
    monkeypatch.setattr("notebook_utils.delaunay_command_prefix", lambda _root: ["test-delaunay"])

    def generate(_exe: str, args: list[str], **_options: object) -> None:
        artifact = visualization_artifact()
        seed = int(args[args.index("--seed") + 1])
        for site in artifact["vertices"]:
            site["coordinates"][0] += seed
        Path(args[args.index("--output") + 1]).write_text(json.dumps(artifact), encoding="utf-8")

    monkeypatch.setattr("research_repo_tools.process.run_command_live", generate)
    kernels: list[dict[str, Any]] = [{}, {}]
    for seed, kernel in enumerate(kernels, 1):
        monkeypatch.setenv("DELAUNAY_QUICKSTART_SEED", str(seed))
        exec(compile(cells["generate-3d-code"], str(path), "exec"), kernel)  # noqa: S102 - repository cell with stubbed CLI
    for seed, kernel in enumerate(kernels, 1):
        exec(compile(cells["summarize-3d-code"], str(path), "exec"), kernel)  # noqa: S102 - repository summary cell
        assert kernel["coordinates"]["a"][0] == seed


def test_quickstart_readme_cell_is_typed_orchestration() -> None:
    """Reusable selection and rendering logic stays out of the notebook cell."""
    notebook = json.loads((REPO_ROOT / "notebooks" / "00_quickstart.ipynb").read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell.get("id") == "readme-figure-code")
    source = "".join(cell["source"])

    assert len(source.splitlines()) <= 75
    assert "render_readme_figure(" in source
    assert "convex_hull_facets(" in source
    assert "def " not in source


@pytest.mark.parametrize(
    ("minimum", "maximum", "expected_x_limits"),
    [
        pytest.param(0.0, 1.0, (-0.68, 1.68), id="ordinary"),
        pytest.param(1.0e308, 1.1e308, (9.32e307, 1.168e308), id="large-positive"),
        pytest.param(-1.1e308, -1.0e308, (-1.168e308, -9.32e307), id="large-negative"),
        pytest.param(-1.0e307, 1.0e307, (-2.36e307, 2.36e307), id="opposite-signs"),
    ],
)
def test_load_visualization_3d_derives_edges_faces_and_limits(tmp_path: Path, minimum: float, maximum: float, expected_x_limits: tuple[float, float]) -> None:
    path = tmp_path / "visualization.json"
    data = visualization_artifact()
    for vertex in data["vertices"]:
        vertex["coordinates"][0] = maximum if vertex["id"] == "b" else minimum
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

    artifact = load_visualization_3d(path)

    assert len(artifact.coordinates) == 4
    assert len(artifact.edges) == 6
    for edge in artifact.edges:
        assert all(map(math.isfinite, visualization_module.edge_sort_key(edge, artifact.coordinates)))
    assert len(artifact.boundary_faces) == 4
    assert artifact.axis_limits[0] == pytest.approx(expected_x_limits)
    expected_span = expected_x_limits[1] - expected_x_limits[0]
    for axis, (lower, upper) in enumerate(artifact.axis_limits):
        assert math.isfinite(lower)
        assert math.isfinite(upper)
        assert lower < upper
        assert upper - lower == pytest.approx(expected_span)
        assert all(lower <= point[axis] <= upper for point in artifact.coordinates.values())


@pytest.mark.parametrize(
    ("axis", "minimum", "maximum", "message"),
    [
        pytest.param(2, -1.0e308, 1.0e308, "coordinate span for axis z must be finite", id="coordinate-span-overflow"),
        pytest.param(1, 0.0, 1.6e308, "padded display half-span must be finite", id="padding-overflow"),
        pytest.param(0, 1.3e308, 1.7e308, "derived display limits for axis x", id="endpoint-overflow"),
        pytest.param(0, -4.0e307, 4.0e307, "derived display limits for axis x", id="display-span-overflow"),
        pytest.param(1, 1.0e308, 1.0e308, "derived display limits for axis y", id="collapsed-limits"),
    ],
)
def test_load_visualization_3d_rejects_unrepresentable_limits(tmp_path: Path, axis: int, minimum: float, maximum: float, message: str) -> None:
    path = tmp_path / "visualization.json"
    data = visualization_artifact()
    for vertex in data["vertices"]:
        vertex["coordinates"][axis] = maximum if vertex["id"] == "b" else minimum
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_visualization_3d(path)


@pytest.mark.parametrize(
    ("limits", "scale", "expected"),
    [
        ((0.0, 1.0), 0.3, (0.35, 0.65)),
        ((1.0e308, 1.1e308), 0.5, (1.025e308, 1.075e308)),
        ((-1.1e308, -1.0e308), 0.5, (-1.075e308, -1.025e308)),
    ],
)
def test_scaled_axis_limits_preserve_representable_ranges(limits: tuple[float, float], scale: float, expected: tuple[float, float]) -> None:
    for result in scaled_axis_limits((limits, limits, limits), scale):
        assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("limits", "scale", "message"),
    [
        pytest.param((1.3e308, 1.7e308), 2.0, "scaled display limits for axis y", id="endpoint-overflow"),
        pytest.param((-5.0e307, 5.0e307), 2.0, "scaled display limits for axis y", id="display-span-overflow"),
        pytest.param((1.0e308, 1.1e308), 1.0e-320, "scaled display limits for axis y", id="collapsed-limits"),
        pytest.param((-1.0e308, 1.0e308), 0.1, "input display limits for axis y", id="invalid-input-span"),
    ],
)
def test_scaled_axis_limits_reject_unrepresentable_ranges(limits: tuple[float, float], scale: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        scaled_axis_limits(((-0.5, 0.5), limits, (-0.5, 0.5)), scale)


@pytest.mark.parametrize("schema_version", [1, 2])
def test_load_visualization_3d_accepts_nonperiodic_schema_versions(tmp_path: Path, schema_version: int) -> None:
    """Both export generations retain the same Euclidean plotting geometry."""
    path = tmp_path / "visualization.json"
    data = visualization_artifact()
    data["metadata"].update(schema_version=schema_version, topology_kind="Euclidean")
    path.write_text(json.dumps(data), encoding="utf-8")

    artifact = load_visualization_3d(path)

    assert artifact.metadata["schema_version"] == schema_version
    assert dict(artifact.coordinates) == {"a": (0.0, 0.0, 0.0), "b": (1.0, 0.0, 0.0), "c": (0.0, 1.0, 0.0), "d": (0.0, 0.0, 1.0)}
    assert dict(artifact.simplices) == {"tet": ("a", "b", "c", "d")}
    assert len(artifact.edges) == 6
    assert len(artifact.boundary_faces) == 4


@pytest.mark.parametrize("kind", ["toroidal", "unknown", 3, [], None])
def test_load_visualization_rejects_invalid_topology(tmp_path: Path, kind: object) -> None:
    path = tmp_path / "visualization.json"
    data = visualization_artifact()
    data["metadata"]["topology_kind"] = kind
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError if isinstance(kind, str) else TypeError, match="topology_kind"):
        load_visualization_3d(path)


@pytest.mark.parametrize("schema_version", [1, 2])
@pytest.mark.parametrize("periodic_evidence", ["topology", "offsets", "both"])
def test_load_visualization_3d_rejects_periodic_geometry(tmp_path: Path, schema_version: int, periodic_evidence: str) -> None:
    """Quotient coordinates cannot be silently rendered as a Euclidean mesh."""
    path = tmp_path / "visualization.json"
    data = visualization_artifact()
    data["metadata"].update(schema_version=schema_version, topology_kind="Toroidal" if periodic_evidence != "offsets" else "Euclidean")
    if periodic_evidence != "topology":
        data["periodic"] = {"periods": [2.0, 2.0, 2.0], "simplex_vertex_offsets": {"tet": [[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]}}
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="periodic visualization requires lifted simplex charts"):
        load_visualization_3d(path)


@pytest.mark.parametrize("schema_version", [0, 3])
def test_load_visualization_3d_rejects_unsupported_schema_versions(tmp_path: Path, schema_version: int) -> None:
    path = tmp_path / "visualization.json"
    data = visualization_artifact()
    data["metadata"]["schema_version"] = schema_version
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported visualization schema_version"):
        load_visualization_3d(path)


@pytest.mark.parametrize("schema_version", [True, 1.0, "1"])
def test_load_visualization_3d_rejects_non_integer_schema_version(tmp_path: Path, schema_version: object) -> None:
    """Generic visualization schema versions must be exact integers."""
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["metadata"]["schema_version"] = schema_version
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(TypeError, match="visualization schema_version must be an integer"):
        load_visualization_3d(path)


def test_spherical_hero_rejects_pinched_vertex_links(tmp_path: Path) -> None:
    artifact = spherical_hero_artifact()
    # Two triangular bipyramids share both poles. Edge counts and Euler
    # characteristic agree with a sphere, but each pole has two link cycles.
    artifact["vertices"].extend([[0.6, 0.8, 0.0], [-0.6, -0.8, 0.0]])
    artifact["simplices"] = [[pole, ring[i], ring[(i + 1) % 3]] for ring in ((0, 2, 6), (1, 3, 7)) for pole in (4, 5) for i in range(3)]
    path = tmp_path / "pinched.json"
    write_spherical_hero(path, artifact)
    with pytest.raises(ValueError, match="one connected link"):
        load_spherical_hero(path, expected_vertex_count=8)


def test_spherical_hero_rejects_coincident_vertices(tmp_path: Path) -> None:
    artifact = spherical_hero_artifact()
    artifact["vertices"][1] = artifact["vertices"][0]
    path = tmp_path / "duplicate.json"
    write_spherical_hero(path, artifact)
    with pytest.raises(ValueError, match="distinct coordinates"):
        load_spherical_hero(path, expected_vertex_count=6)


def test_load_spherical_hero_returns_validated_records(tmp_path: Path) -> None:
    """The spherical parser returns immutable, shape-safe plotting records."""
    path = tmp_path / "spherical.json"
    write_spherical_hero(path)

    artifact = load_spherical_hero(path, expected_vertex_count=6)

    assert len(artifact.vertices) == 6
    assert artifact.vertices[0] == (1.0, 0.0, 0.0)
    assert len(artifact.simplices) == 8
    assert artifact.simplices[0] == (0, 2, 4)


@pytest.mark.parametrize(
    ("triangle", "message"),
    [([4, 2, 0], "duplicate triangle"), ([0, 1, 4], "exactly two triangles")],
)
def test_load_spherical_hero_rejects_invalid_triangle_incidence(tmp_path: Path, triangle: list[int], message: str) -> None:
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact["simplices"][-1] = triangle
    write_spherical_hero(path, artifact)

    with pytest.raises(ValueError, match=message):
        load_spherical_hero(path, expected_vertex_count=6)


@pytest.mark.parametrize("schema_version", [True, 1.0, "1"])
def test_load_spherical_hero_rejects_non_integer_schema_version(tmp_path: Path, schema_version: object) -> None:
    """Spherical schema versions must be exact JSON integers."""
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact["schema_version"] = schema_version
    write_spherical_hero(path, artifact)

    with pytest.raises(TypeError, match="spherical hero schema_version must be an integer"):
        load_spherical_hero(path, expected_vertex_count=6)


@pytest.mark.parametrize("coordinate", [True, "1.0"])
def test_load_spherical_hero_rejects_non_numeric_coordinate_before_conversion(tmp_path: Path, coordinate: object) -> None:
    """Coordinate coercion must not admit booleans or numeric strings."""
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact["vertices"][0][0] = coordinate
    write_spherical_hero(path, artifact)

    with pytest.raises(TypeError, match=r"vertices\[0\]\[0\] must be a finite JSON number"):
        load_spherical_hero(path, expected_vertex_count=6)


def test_load_spherical_hero_rejects_non_finite_coordinate(tmp_path: Path) -> None:
    """Non-finite JSON coordinates fail before conversion or plotting."""
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact["vertices"][0][0] = float("inf")
    write_spherical_hero(path, artifact)

    with pytest.raises(ValueError, match="JSON artifact contains non-finite value Infinity"):
        load_spherical_hero(path, expected_vertex_count=6)


@pytest.mark.parametrize("simplex_index", [True, 0.0, "0"])
def test_load_spherical_hero_rejects_non_integer_simplex_index(tmp_path: Path, simplex_index: object) -> None:
    """Simplex indices must be exact JSON integers before array conversion."""
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact["simplices"][0][0] = simplex_index
    write_spherical_hero(path, artifact)

    with pytest.raises(TypeError, match=r"simplices\[0\]\[0\] must be an integer"):
        load_spherical_hero(path, expected_vertex_count=6)


def test_load_spherical_hero_rejects_out_of_range_simplex_index(tmp_path: Path) -> None:
    """Every simplex index must refer to a parsed vertex."""
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact["simplices"][0][0] = 6
    write_spherical_hero(path, artifact)

    with pytest.raises(IndexError, match=r"simplices\[0\]\[0\] index 6 is outside 0\.\.5"):
        load_spherical_hero(path, expected_vertex_count=6)


def test_load_spherical_hero_rejects_repeated_simplex_index(tmp_path: Path) -> None:
    """A triangular simplex must carry three distinct vertex indices."""
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact["simplices"][0] = [0, 0, 4]
    write_spherical_hero(path, artifact)

    with pytest.raises(ValueError, match="must contain three distinct vertex indices"):
        load_spherical_hero(path, expected_vertex_count=6)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("vertices", [1.0, 0.0], r"vertices\[0\] must contain exactly three coordinates"),
        ("simplices", [0, 1], r"simplices\[0\] must contain exactly three vertex indices"),
    ],
)
def test_load_spherical_hero_rejects_malformed_nested_shape(tmp_path: Path, field: str, replacement: list[float], message: str) -> None:
    """Nested coordinate and index arrays retain their required widths."""
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact[field][0] = replacement
    write_spherical_hero(path, artifact)

    with pytest.raises(TypeError, match=message):
        load_spherical_hero(path, expected_vertex_count=6)


@pytest.mark.parametrize("point", [[2.0, 0.0, 0.0], [1e154, 1e154, 0.0]])
def test_load_spherical_hero_rejects_non_unit_vertex(tmp_path: Path, point: list[float]) -> None:
    """Parsed hero vertices must retain the spherical scientific invariant."""
    path = tmp_path / "spherical.json"
    artifact = spherical_hero_artifact()
    artifact["vertices"][0] = point
    write_spherical_hero(path, artifact)

    with pytest.raises(ValueError, match=r"vertices\[0\] must lie on the unit sphere"):
        load_spherical_hero(path, expected_vertex_count=6)


def test_load_visualization_3d_rejects_unknown_vertex_reference(tmp_path: Path) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["simplices"][0]["vertex_ids"][3] = "missing"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(KeyError, match="unknown vertex"):
        load_visualization_3d(path)


def test_load_visualization_3d_rejects_repeated_simplex_vertex(tmp_path: Path) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["simplices"][0]["vertex_ids"][1] = "a"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="four distinct vertex IDs"):
        load_visualization_3d(path)


def test_load_visualization_3d_rejects_facet_incompatible_neighbor(tmp_path: Path) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["vertices"].append({"id": "e", "coordinates": [1.0, 1.0, 1.0]})
    artifact["simplices"].append({"id": "other", "vertex_ids": ["e", "a", "b", "c"]})
    artifact["adjacency"][0]["neighbor_simplex_id"] = "other"
    artifact["adjacency"].extend({"simplex_id": "other", "facet_index": index, "neighbor_simplex_id": "tet" if index == 0 else None} for index in range(4))
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match=r"source facet vertex .* is absent from the neighbor"):
        load_visualization_3d(path)


def test_load_visualization_3d_rejects_nonreciprocal_self_neighbor(tmp_path: Path) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["adjacency"][0]["neighbor_simplex_id"] = "tet"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="self-referential adjacency is invalid"):
        load_visualization_3d(path)


def test_load_visualization_3d_rejects_two_self_neighbor_slots(tmp_path: Path) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["adjacency"][0]["neighbor_simplex_id"] = "tet"
    artifact["adjacency"][1]["neighbor_simplex_id"] = "tet"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="self-referential adjacency is invalid"):
        load_visualization_3d(path)


def test_load_visualization_3d_rejects_nonreciprocal_ordinary_neighbor(tmp_path: Path) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["vertices"].append({"id": "e", "coordinates": [1.0, 1.0, 1.0]})
    artifact["simplices"].append({"id": "other", "vertex_ids": ["e", "b", "c", "d"]})
    artifact["adjacency"][0]["neighbor_simplex_id"] = "other"
    artifact["adjacency"].extend({"simplex_id": "other", "facet_index": index, "neighbor_simplex_id": None} for index in range(4))
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="distinct reciprocal adjacency"):
        load_visualization_3d(path)


def test_load_visualization_3d_rejects_shared_facet_marked_boundary(tmp_path: Path) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["vertices"].append({"id": "e", "coordinates": [1.0, 1.0, 1.0]})
    artifact["simplices"].append({"id": "other", "vertex_ids": ["e", "b", "c", "d"]})
    artifact["adjacency"].extend({"simplex_id": "other", "facet_index": index, "neighbor_simplex_id": None} for index in range(4))
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match=r"shared facet .*distinct reciprocal adjacency"):
        load_visualization_3d(path)


@pytest.mark.parametrize(
    ("added_simplices", "message"),
    [([("d", "c", "b", "a")], "repeats tetrahedron"), ([("e", "b", "c", "d"), ("f", "b", "c", "d")], "expected at most two")],
)
def test_load_visualization_3d_rejects_invalid_facet_incidence(tmp_path: Path, added_simplices: list[tuple[str, ...]], message: str) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["vertices"].extend([{"id": "e", "coordinates": [1.0, 1.0, 1.0]}, {"id": "f", "coordinates": [2.0, 1.0, 1.0]}])
    for index, vertices in enumerate(added_simplices):
        simplex_id = f"extra-{index}"
        artifact["simplices"].append({"id": simplex_id, "vertex_ids": vertices})
        artifact["adjacency"].extend({"simplex_id": simplex_id, "facet_index": slot, "neighbor_simplex_id": None} for slot in range(4))
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_visualization_3d(path)


def test_load_visualization_3d_accepts_reciprocal_facet_neighbors(tmp_path: Path) -> None:
    path = tmp_path / "visualization.json"
    artifact = visualization_artifact()
    artifact["vertices"].append({"id": "e", "coordinates": [1.0, 1.0, 1.0]})
    artifact["simplices"].append({"id": "other", "vertex_ids": ["e", "b", "c", "d"]})
    artifact["adjacency"][0]["neighbor_simplex_id"] = "other"
    artifact["adjacency"].extend({"simplex_id": "other", "facet_index": index, "neighbor_simplex_id": "tet" if index == 0 else None} for index in range(4))
    path.write_text(json.dumps(artifact), encoding="utf-8")

    loaded = load_visualization_3d(path)

    assert loaded.neighbors["tet"][0] == "other"
    assert loaded.neighbors["other"][0] == "tet"
    assert len(loaded.boundary_faces) == 6
