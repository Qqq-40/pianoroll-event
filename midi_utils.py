from typing import Union

import numpy as np
import torch

Array = Union[np.ndarray, torch.Tensor]


def as_array(values: Array) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def validate_patch(height: int, width: int) -> None:
    if height <= 0 or width <= 0 or height * width != 8:
        raise ValueError("Patch dimensions must be positive and contain exactly eight cells.")


def image_to_patch_tokens(image: Array, patch_height: int = 2, patch_width: int = 4) -> np.ndarray:
    validate_patch(patch_height, patch_width)
    image = as_array(image)
    if image.ndim != 2 or image.shape[0] % patch_height:
        raise ValueError("Expected a piano roll with a compatible number of pitches.")
    if not np.all((image == 0) | (image == 1)):
        raise ValueError("Piano roll values must be binary.")
    padding = -image.shape[1] % patch_width
    if padding:
        image = np.pad(image, ((0, 0), (0, padding)))
    rows, columns = image.shape[0] // patch_height, image.shape[1] // patch_width
    patches = image.reshape(rows, patch_height, columns, patch_width)
    bits = patches.transpose(2, 0, 1, 3).reshape(columns, rows, 8)
    return np.packbits(bits.astype(np.uint8), axis=-1, bitorder="big")[..., 0].astype(np.int64)


def patch_tokens_to_image(
    tokens: Array, patch_height: int = 2, patch_width: int = 4
) -> torch.Tensor:
    validate_patch(patch_height, patch_width)
    tokens = as_array(tokens)
    if tokens.ndim != 2 or not np.issubdtype(tokens.dtype, np.integer) or np.any(tokens < 0):
        raise ValueError("Expected a two-dimensional array of nonnegative integer tokens.")
    columns, rows = tokens.shape
    values = np.where(tokens < 256, tokens, 0).astype(np.uint8)
    bits = np.unpackbits(values[..., None], axis=-1, bitorder="big")
    patches = bits.reshape(columns, rows, patch_height, patch_width)
    image = patches.transpose(1, 2, 0, 3).reshape(rows * patch_height, columns * patch_width)
    return torch.from_numpy(image).float()


def pianoroll_to_multitrack(pianoroll: Array, velocity: int = 64, tempo: float = 60):
    import pypianoroll

    roll = as_array(pianoroll)
    if roll.ndim != 2 or roll.shape[0] != 128:
        raise ValueError("Expected a piano roll with 128 MIDI pitches.")
    if not 1 <= velocity <= 127 or tempo <= 0:
        raise ValueError("Invalid MIDI velocity or tempo.")
    values = (roll > 0).T.astype(np.uint8) * velocity
    track = pypianoroll.StandardTrack(pianoroll=values, program=0, is_drum=False, name="Piano")
    return pypianoroll.Multitrack(tracks=[track], tempo=np.full(len(values), tempo))
