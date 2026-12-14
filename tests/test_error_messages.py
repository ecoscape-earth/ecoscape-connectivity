"""Tests for the error messages of common failures (issue #41).

Each test checks that a wrong path or mismatched layers give a message that
names the argument, the cause and the fix.
"""

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rasterio.errors import RasterioIOError

from ecoscape_connectivity import (
    analyze_tiles,
    connectivity_and_flow,
    read_transmission_csv,
)
from tests.helpers import (
    ORIGIN_X,
    ORIGIN_Y,
    PIXEL_SIZE,
    Recorder,
    write_geotiff,
)

HEIGHT, WIDTH = 20, 30


@pytest.fixture
def habitat(tmp_path: Path) -> str:
    """Return the path of a habitat layer that is habitat everywhere."""
    return write_geotiff(tmp_path / "habitat.tif", np.ones((HEIGHT, WIDTH), np.uint8))


@pytest.fixture
def permeability(tmp_path: Path) -> str:
    """Return the path of a permeability layer on the same grid as habitat."""
    return write_geotiff(
        tmp_path / "permeability.tif", np.ones((HEIGHT, WIDTH), np.float32)
    )


def run(tmp_path: Path, **kwargs: Any) -> None:
    """Run analyze_tiles with a fake analysis on small layers; kwargs
    override the defaults.
    """
    analyze_tiles(
        Recorder(),
        **{
            "connectivity_layer": str(tmp_path / "connectivity.tif"),
            "flow_layer": str(tmp_path / "flow.tif"),
            "tile_size": 10,
            "border_size": 2,
            **kwargs,
        },
    )


def assert_names_path(error: RasterioIOError, name: str, path: Path) -> None:
    """Check that error gives the path, and that its note names the argument
    and, for an absolute path, nothing more.
    """
    assert str(path) in str(error)
    assert error.__notes__ == [f"The path comes from {name}."]


@pytest.mark.parametrize(
    "name", ["habitat_layer", "permeability_layer", "landcover_layer"]
)
def test_missing_input(tmp_path: Path, permeability: str, name: str) -> None:
    """Check that a wrong input path names the argument and the path."""
    missing = tmp_path / "typo.tif"
    inputs: dict[str, Any] = {"permeability_layer": permeability, name: str(missing)}
    if name == "landcover_layer":
        inputs = {"landcover_layer": str(missing), "permeability_table": {1: 1.0}}
    with pytest.raises(RasterioIOError, match="No such file or directory") as error:
        run(tmp_path, **inputs)
    assert_names_path(error.value, name, missing)


def test_missing_input_connectivity_and_flow(tmp_path: Path, permeability: str) -> None:
    """Check that connectivity_and_flow passes on the note naming the input."""
    missing = tmp_path / "typo.tif"
    with pytest.raises(RasterioIOError) as error:
        connectivity_and_flow(
            habitat_layer=str(missing),
            permeability_layer=permeability,
            connectivity_layer=str(tmp_path / "connectivity.tif"),
            compute_flow=False,
            dispersal_distance=2,
            num_simulations=1,
            device="cpu",
        )
    assert_names_path(error.value, "habitat_layer", missing)


def test_missing_input_relative_path(
    tmp_path: Path, permeability: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the note on a relative path gives the folder it starts from."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RasterioIOError) as error:
        run(tmp_path, habitat_layer="typo.tif", permeability_layer=permeability)
    assert error.value.__notes__ == [
        (
            "The path comes from habitat_layer. Relative paths start from the "
            f"folder Python runs in, {tmp_path}."
        )
    ]


def test_missing_input_url(tmp_path: Path, permeability: str) -> None:
    """Check that the note on a URL, which doesn't start from the current
    folder, only names the argument.
    """
    missing = f"file://{tmp_path / 'typo.tif'}"
    with pytest.raises(RasterioIOError) as error:
        run(tmp_path, habitat_layer=missing, permeability_layer=permeability)
    assert error.value.__notes__ == ["The path comes from habitat_layer."]


def test_input_is_not_geotiff(tmp_path: Path, permeability: str) -> None:
    """Check that a file that isn't a raster, such as the permeability CSV,
    names the argument.
    """
    csv_path = tmp_path / "permeability.csv"
    csv_path.write_text("map_code,transmission\n1,1\n")
    with pytest.raises(RasterioIOError, match="not recognized") as error:
        run(tmp_path, habitat_layer=str(csv_path), permeability_layer=permeability)
    assert_names_path(error.value, "habitat_layer", csv_path)


@pytest.mark.parametrize("name", ["connectivity_layer", "flow_layer"])
def test_missing_output_folder(tmp_path: Path, permeability: str, name: str) -> None:
    """Check that an output in a folder that doesn't exist names the argument."""
    output = tmp_path / "missing" / "x.tif"
    with pytest.raises(RasterioIOError, match="No such file or directory") as error:
        run(tmp_path, permeability_layer=permeability, **{name: str(output)})
    assert_names_path(error.value, name, output)


@pytest.mark.parametrize("name", ["permeability_layer", "landcover_layer"])
def test_different_size(tmp_path: Path, habitat: str, name: str) -> None:
    """Check that layers of different sizes give both sizes."""
    wider = write_geotiff(
        tmp_path / "wider.tif", np.ones((HEIGHT, WIDTH + 1), np.uint8)
    )
    with pytest.raises(
        ValueError,
        match=f"habitat_layer and {name} must have the same size, but "
        f"habitat_layer is {WIDTH} x {HEIGHT} pixels and {name} is "
        f"{WIDTH + 1} x {HEIGHT} pixels",
    ):
        run(
            tmp_path,
            habitat_layer=habitat,
            **{name: wider, "permeability_table": {1: 1.0}},
        )


def test_different_crs(tmp_path: Path, habitat: str) -> None:
    """Check that layers in different coordinate reference systems give both."""
    # UTM zone 11N, next to the zone 10N of the habitat.
    other_zone = write_geotiff(
        tmp_path / "other_zone.tif",
        np.ones((HEIGHT, WIDTH), np.float32),
        crs="EPSG:32611",
    )
    with pytest.raises(
        ValueError,
        match="must use the same coordinate reference system, but habitat_layer "
        "uses EPSG:32610 and permeability_layer uses EPSG:32611",
    ):
        run(tmp_path, habitat_layer=habitat, permeability_layer=other_zone)


@pytest.mark.parametrize(
    "origin, pixel_size",
    [
        pytest.param(
            (ORIGIN_X + PIXEL_SIZE / 2, ORIGIN_Y), PIXEL_SIZE, id="half-pixel-shift"
        ),
        pytest.param((ORIGIN_X, ORIGIN_Y), PIXEL_SIZE * 2, id="other-pixel-size"),
        # Ten times the allowed thousandth of a pixel.
        pytest.param(
            (ORIGIN_X + PIXEL_SIZE / 100, ORIGIN_Y),
            PIXEL_SIZE,
            id="hundredth-pixel-shift",
        ),
    ],
)
def test_different_grid(
    tmp_path: Path, habitat: str, origin: tuple[float, float], pixel_size: float
) -> None:
    """Check that layers of the same size on different pixel grids give both
    grids.
    """
    shifted = write_geotiff(
        tmp_path / "shifted.tif",
        np.ones((HEIGHT, WIDTH), np.float32),
        origin=origin,
        pixel_size=pixel_size,
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "habitat_layer and permeability_layer must be on the same pixel "
            f"grid, but habitat_layer has pixels of {float(PIXEL_SIZE)} x "
            f"{float(PIXEL_SIZE)} with the top left corner at "
            f"({float(ORIGIN_X)}, {float(ORIGIN_Y)}), and permeability_layer "
            f"has pixels of {float(pixel_size)} x {float(pixel_size)} with the "
            f"top left corner at ({float(origin[0])}, {float(origin[1])})"
        ),
    ):
        run(tmp_path, habitat_layer=habitat, permeability_layer=shifted)


def test_tiny_grid_difference_is_allowed(tmp_path: Path, habitat: str) -> None:
    """Check that a grid shifted by a ten-thousandth of a pixel, as from
    rounding, is accepted.
    """
    nearly_aligned = write_geotiff(
        tmp_path / "nearly_aligned.tif",
        np.ones((HEIGHT, WIDTH), np.float32),
        origin=(ORIGIN_X + PIXEL_SIZE * 1e-4, ORIGIN_Y),
    )
    run(tmp_path, habitat_layer=habitat, permeability_layer=nearly_aligned)
    assert (tmp_path / "connectivity.tif").exists()


def test_missing_csv(tmp_path: Path) -> None:
    """Check that a wrong permeability CSV path gives the full path."""
    missing = tmp_path / "typo.csv"
    with pytest.raises(
        FileNotFoundError,
        match="Permeability CSV file not found: " + re.escape(str(missing)),
    ):
        read_transmission_csv(str(missing))


@pytest.mark.parametrize(
    "contents, columns",
    [
        pytest.param(
            "code,transmission\n1,1\n", "code, transmission", id="no-map-code"
        ),
        pytest.param(
            "map_code,permeability\n1,1\n", "map_code, permeability", id="no-value"
        ),
        pytest.param("", "none, the file is empty", id="empty"),
    ],
)
def test_csv_without_columns(tmp_path: Path, contents: str, columns: str) -> None:
    """Check that a CSV without the needed columns lists the columns it has."""
    csv_path = tmp_path / "permeability.csv"
    csv_path.write_text(contents)
    with pytest.raises(
        ValueError,
        match="needs a map_code column, and a transmission or resistance column, "
        f"but its columns are: {columns}",
    ):
        read_transmission_csv(str(csv_path))


@pytest.mark.parametrize(
    "row, message",
    [
        pytest.param(
            "forest,0.5", "map_code 'forest' and transmission '0.5'", id="code"
        ),
        pytest.param("21,high", "map_code '21' and transmission 'high'", id="value"),
        pytest.param("21", "map_code '21' and transmission None", id="missing-value"),
    ],
)
def test_csv_with_bad_value(tmp_path: Path, row: str, message: str) -> None:
    """Check that a value that isn't a number gives its line."""
    csv_path = tmp_path / "permeability.csv"
    csv_path.write_text(f"map_code,transmission\n11,0.25\n{row}\n")
    with pytest.raises(
        ValueError, match=f"Line 3 of the permeability CSV .* has {message}"
    ):
        read_transmission_csv(str(csv_path))


def test_csv_with_byte_order_mark(tmp_path: Path) -> None:
    """Check that a CSV saved by Excel, which starts with a byte order mark, is read."""
    csv_path = tmp_path / "permeability.csv"
    csv_path.write_text("map_code,transmission\n11,0.25\n", encoding="utf-8-sig")
    assert read_transmission_csv(str(csv_path)) == {11: 0.25}
