"""Projections of image stacks with shape ``(n_frames, height, width)``."""
import numpy as np
from numpy.fft import fft2, fftshift


def _validate_stack(stack: np.ndarray, name: str = "stack") -> None:
    """Check that ``stack`` is a non-empty, real-valued 3D image stack."""
    if stack.ndim != 3:
        raise ValueError(
            f"Expected {name} with shape (n_frames, height, width), "
            f"got {stack.shape}."
        )

    if not (
        np.issubdtype(stack.dtype, np.integer)
        or np.issubdtype(stack.dtype, np.floating)
    ):
        raise TypeError(f"Unsupported {name} data type: {stack.dtype}")

    if stack.size == 0:
        raise ValueError(f"{name} must not be empty, got shape {stack.shape}.")



def max_intensity_projection(stack: np.ndarray, axis: int = 0) -> np.ndarray:
    r"""
    Compute the maximum intensity projection of an image stack.

    With the default ``axis=0``, the projection runs over the frames:

    .. math::

        P(y, x) = \max_{i} D_i(y, x)

    Parameters
    ----------
    stack : np.ndarray
        Image stack with shape ``(n_frames, height, width)``.
    axis : int, optional
        Axis to project along. The default, 0, is the frame axis.

    Returns
    -------
    np.ndarray
        2D projection with the same data type as ``stack``. With the default
        axis, its shape is ``(height, width)``.

    Raises
    ------
    ValueError
        If ``stack`` is not three-dimensional or is empty.
    TypeError
        If ``stack`` does not contain real numeric data.
    """
    _validate_stack(stack)

    return np.max(stack, axis=axis)




def max_spectrum_projection(stack: np.ndarray) -> np.ndarray:
    r"""
    Project the Fourier magnitude spectra of a stack onto their maximum.

    Each frame is Fourier transformed in 2D, and the pixel-wise maximum of
    the magnitudes is taken over all frames:

    .. math::

        S(k_y, k_x) = \max_{i} \left| \mathcal{F}\{D_i\}(k_y, k_x) \right|

    The result is shifted so that the zero frequency is at index
    ``(height // 2, width // 2)``.

    Parameters
    ----------
    stack : np.ndarray
        Image stack with shape ``(n_frames, height, width)``.

    Returns
    -------
    np.ndarray
        Centered magnitude spectrum with shape ``(height, width)`` and data
        type ``float32``.

    Raises
    ------
    ValueError
        If ``stack`` is not three-dimensional or is empty.
    TypeError
        If ``stack`` does not contain real numeric data.

    Notes
    -----
    Frames are transformed one at a time, so the additional memory needed
    does not grow with the number of frames.

    The output is linear. For display, ``np.log1p(result)`` is usually more
    informative because the zero-frequency peak tends to dominate.
    """
    _validate_stack(stack)

    max_magnitude = np.zeros(stack.shape[1:], dtype=np.float32)

    for frame in stack:
        np.maximum(max_magnitude, np.abs(fft2(frame)), out=max_magnitude)

    # The shift is identical for every frame, so apply it once at the end.
    return fftshift(max_magnitude)