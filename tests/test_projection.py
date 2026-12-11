from microscopy_preprocessing import max_intensity_projection, max_spectrum_projection
import numpy as np
import pytest


@pytest.fixture
def stack():
    rng = np.random.default_rng(seed=0)
    return rng.integers(0, 1000, size=(4, 6, 7), dtype=np.uint16)


# --- max_intensity_projection ---------------------------------------------


def test_mip_takes_pixelwise_maximum_over_frames():
    data = np.array([[[1, 8], [3, 4]], [[5, 2], [7, 0]]])

    result = max_intensity_projection(data)

    np.testing.assert_array_equal(result, [[5, 8], [7, 4]])


@pytest.mark.parametrize("axis, shape", [(0, (6, 7)), (1, (4, 7)), (2, (4, 6))])
def test_mip_projects_along_requested_axis(stack, axis, shape):
    result = max_intensity_projection(stack, axis=axis)

    assert result.shape == shape
    np.testing.assert_array_equal(result, stack.max(axis=axis))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32])
def test_mip_preserves_dtype(dtype):
    result = max_intensity_projection(np.ones((2, 3, 4), dtype=dtype))

    assert result.dtype == dtype


# --- max_spectrum_projection ----------------------------------------------


@pytest.mark.parametrize("height, width", [(8, 8), (7, 9), (6, 11)])
def test_spectrum_of_constant_frame_is_a_centered_peak(height, width):
    data = np.full((1, height, width), 3.0)
    expected = np.zeros((height, width))
    expected[height // 2, width // 2] = 3.0 * height * width

    result = max_spectrum_projection(data)

    np.testing.assert_allclose(result, expected, atol=1e-4)


def test_spectrum_of_impulse_is_flat():
    data = np.zeros((1, 5, 6))
    data[0, 2, 3] = 2.0

    result = max_spectrum_projection(data)

    np.testing.assert_allclose(result, 2.0, rtol=1e-6)


def test_spectrum_combines_peaks_from_all_frames():
    size = 16
    y, x = np.mgrid[:size, :size]
    waves_x = np.cos(2 * np.pi * 3 * x / size)
    waves_y = np.cos(2 * np.pi * 5 * y / size)

    result = max_spectrum_projection(np.stack([waves_x, waves_y]))

    c = size // 2
    expected = np.zeros((size, size))
    expected[c, [c - 3, c + 3]] = size**2 / 2
    expected[[c - 5, c + 5], c] = size**2 / 2
    np.testing.assert_allclose(result, expected, atol=1e-4)


def test_spectrum_matches_direct_computation(stack):
    spectra = np.abs(np.fft.fft2(stack))
    expected = np.fft.fftshift(spectra.max(axis=0))

    result = max_spectrum_projection(stack)

    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_spectrum_returns_float32_image(stack):
    result = max_spectrum_projection(stack)

    assert result.shape == stack.shape[1:]
    assert result.dtype == np.float32


# --- shared behaviour -----------------------------------------------------

FUNCTIONS = [max_intensity_projection, max_spectrum_projection]


@pytest.mark.parametrize("func", FUNCTIONS)
def test_input_is_not_modified(func, stack):
    original = stack.copy()

    func(stack)

    np.testing.assert_array_equal(stack, original)


@pytest.mark.parametrize("func", FUNCTIONS)
def test_nan_propagates(func):
    data = np.ones((3, 4, 4))
    data[1, 0, 0] = np.nan

    assert np.isnan(func(data)).any()


@pytest.mark.parametrize("func", FUNCTIONS)
@pytest.mark.parametrize("shape", [(4,), (4, 4), (2, 2, 4, 4)])
def test_rejects_wrong_number_of_dimensions(func, shape):
    with pytest.raises(ValueError, match="Expected stack with shape"):
        func(np.zeros(shape))


@pytest.mark.parametrize("func", FUNCTIONS)
@pytest.mark.parametrize("shape", [(0, 4, 4), (2, 0, 4), (2, 4, 0)])
def test_rejects_empty_stack(func, shape):
    with pytest.raises(ValueError, match="must not be empty"):
        func(np.zeros(shape))


@pytest.mark.parametrize("func", FUNCTIONS)
@pytest.mark.parametrize("dtype", [bool, np.complex64, object, str])
def test_rejects_unsupported_dtype(func, dtype):
    with pytest.raises(TypeError, match="Unsupported stack data type"):
        func(np.zeros((2, 4, 4), dtype=dtype))