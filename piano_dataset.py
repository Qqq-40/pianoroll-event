import logging
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch
from torch.utils.data import Dataset

from config import (
    CHORD_CLASSES,
    EOS_TOKEN,
    MAX_MEASURES,
    PITCHES,
    STEPS_PER_MEASURE,
    TIME_SIGNATURE_CLASSES,
    TOKENS_PER_MEASURE,
    TOKENS_PER_SEGMENT,
)
from midi_utils import image_to_patch_tokens, validate_patch

REQUIRED_FIELDS = {"idx", "measure_chips", "chord"}


def is_record(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as record:
            return REQUIRED_FIELDS.issubset(record.files)
    except (OSError, ValueError, EOFError, BadZipFile, TypeError):
        return False


class PianoDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        patch_height: int = 2,
        patch_width: int = 4,
        add_eos: bool = True,
        max_measures: int = MAX_MEASURES,
    ) -> None:
        validate_patch(patch_height, patch_width)
        if PITCHES % patch_height or STEPS_PER_MEASURE % patch_width or max_measures <= 0:
            raise ValueError("Invalid patch shape or measure limit.")
        self.patch_shape = (patch_height, patch_width)
        self.add_eos = add_eos
        self.max_measures = max_measures
        files = sorted(path for path in Path(data_dir).glob("*.npz") if path.is_file())
        self.data_files = [path for path in files if is_record(path)]
        if not self.data_files:
            raise ValueError("No compatible NPZ records were found in the dataset directory.")
        skipped = len(files) - len(self.data_files)
        if skipped:
            logging.warning("Skipped %d incompatible dataset files.", skipped)

    def __len__(self) -> int:
        return len(self.data_files)

    def __getitem__(self, index: int) -> torch.Tensor:
        with np.load(self.data_files[index], allow_pickle=False) as record:
            measures = record["measure_chips"]
            chords = record["chord"]
            signature = int(record["idx"].item())
        if measures.shape[1:] != (PITCHES, STEPS_PER_MEASURE) or not len(measures):
            raise ValueError("Expected nonempty piano measures with shape (count, 88, 16).")
        if chords.shape != (len(measures), 2) or np.any((chords < 0) | (chords >= CHORD_CLASSES)):
            raise ValueError("Expected two valid chord labels per measure.")
        if not 0 <= signature < TIME_SIGNATURE_CLASSES:
            raise ValueError("Unsupported time-signature index.")

        roll = measures[: self.max_measures].transpose(1, 0, 2).reshape(PITCHES, -1)
        patches = image_to_patch_tokens(roll, *self.patch_shape)
        tokens = torch.from_numpy(patches).reshape(-1, TOKENS_PER_SEGMENT)
        if self.add_eos:
            eos_shape = (TOKENS_PER_MEASURE // TOKENS_PER_SEGMENT, TOKENS_PER_SEGMENT)
            eos = tokens.new_full(eos_shape, EOS_TOKEN)
            tokens = torch.cat((tokens, eos))
        return tokens
