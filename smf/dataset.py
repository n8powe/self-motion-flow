"""PyTorch frame-pair loader for the compact v2 ZIP downloads."""
import csv
import io
import os
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class FlowPairs(Dataset):
    """Read RGB pairs and optional source-frame labels directly from release shards."""

    def __init__(self, root, split="train_matched", product="rgb", offset=1,
                 scene_label=None, simulated_condition=None):
        if product not in ("rgb", "triplet100", "triplet_all"):
            raise ValueError("Expected rgb, triplet100 or triplet_all")
        if split not in ("train_matched", "val_matched", "test_matched", "fixation_test_matched"):
            raise ValueError(f"Unknown split: {split}")
        if offset not in (1, 3, 9):
            raise ValueError("Supported offsets are 1, 3 and 9 frames")
        root = Path(root).expanduser()
        self.root = root if (root / "clips.csv").is_file() else root / product
        if self.root.name in ("rgb", "triplet100", "triplet_all") and self.root.name != product:
            raise ValueError(f"Requested {product} but selected {self.root}")
        self.product = product
        self.offset = offset
        self.rows = []
        self.ends = []
        total = 0
        with (self.root / "clips.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                if scene_label is not None and row["scene_label"] != scene_label:
                    continue
                if simulated_condition is not None and row["simulated_condition"] != simulated_condition:
                    continue
                count = int(row["frames"]) - offset
                if count > 0:
                    self.rows.append(row)
                    total += count
                    self.ends.append(total)
        self._handles = OrderedDict()
        self._pid = os.getpid()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self):
        return dict(self.__dict__, _handles=OrderedDict())

    def _archive(self, name):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        if name not in self._handles:
            if len(self._handles) == 4:
                self._handles.popitem(last=False)[1].close()
            self._handles[name] = ZipFile(self.root / name)
        self._handles.move_to_end(name)
        return self._handles[name]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.ends, index)
        t = index - (self.ends[i-1] if i else 0)
        row = self.rows[i]
        archive = self._archive(row["archive"])
        prefix = row["prefix"]

        def rgb(frame):
            with Image.open(io.BytesIO(archive.read(f"{prefix}{frame:04}.png"))) as image:
                pixels = np.array(image.convert("RGB"))
            return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)

        def plane(name):
            # The exporter writes C-order NPY v1 arrays. Seek to one time slice.
            with archive.open(prefix + name + ".npy") as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError(f"Unsupported NPY version in {name}")
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                if fortran or dtype.hasobject:
                    raise ValueError(f"Unsupported array layout in {name}")
                stride = int(np.prod(shape[1:])) * dtype.itemsize
                stream.seek(stream.tell() + t * stride)
                data = np.frombuffer(stream.read(stride), dtype).reshape(shape[1:]).copy()
            return torch.from_numpy(data)

        sample = dict(rgb=rgb(t), next_rgb=rgb(t+self.offset), frame=t, offset=self.offset,
                      parent=row["parent"], scene_label=row["scene_label"],
                      simulated_condition=row["simulated_condition"])
        if self.product != "rgb":
            sample.update(depth_m=plane("depth_m").unsqueeze(0), instance=plane("instance"),
                          flow=plane(f"flow_k{self.offset}").permute(2,0,1),
                          valid=plane(f"valid_k{self.offset}"))
        return sample
