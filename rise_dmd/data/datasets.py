# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt datasets and resumable distributed K-repeat sampler."""

import json
import os

import torch
from torch.utils.data import Dataset, Sampler


class TextPromptDataset(Dataset):
    """Dataset for loading plain-text prompts (one prompt per line)."""

    def __init__(self, dataset, split="train", max_samples=-1):
        self.file_path = os.path.join(dataset, f"{split}.txt")
        with open(self.file_path, "r", encoding="utf-8") as stream:
            self.prompts = [line.strip() for line in stream.readlines()]

        if max_samples is not None and max_samples > 0 and len(self.prompts) > max_samples:
            self.prompts = self.prompts[:max_samples]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas


class GenevalPromptDataset(Dataset):
    """Dataset for loading GenEval prompts with JSONL metadata."""

    def __init__(self, dataset, split="train", max_samples=-1):
        self.file_path = os.path.join(dataset, f"{split}_metadata.jsonl")
        with open(self.file_path, "r", encoding="utf-8") as stream:
            self.metadatas = [json.loads(line) for line in stream]
            self.prompts = [item["prompt"] for item in self.metadatas]

        if max_samples is not None and max_samples > 0 and len(self.prompts) > max_samples:
            self.prompts = self.prompts[:max_samples]
            self.metadatas = self.metadatas[:max_samples]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas


class DistributedKRepeatSampler(Sampler):
    """Distributed sampler repeating each prompt ``k`` times without replacement."""

    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.k = k
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed

        self.total_samples = self.num_replicas * self.batch_size
        assert (
            self.total_samples % self.k == 0
        ), f"k can not div n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        self.m = self.total_samples // self.k
        self.epoch = 0

        self._shuffled_indices = None
        self._pointer = 0
        self._shuffle_epoch = 0

    def _get_shuffled_indices(self, generator):
        dataset_size = len(self.dataset)
        return torch.randperm(dataset_size, generator=generator).tolist()

    def __iter__(self):
        while True:
            g = torch.Generator()
            dataset_size = len(self.dataset)

            if self._shuffled_indices is None or self._pointer + self.m > len(self._shuffled_indices):
                g.manual_seed(self.seed + self._shuffle_epoch)
                self._shuffled_indices = self._get_shuffled_indices(g)
                self._pointer = 0
                self._shuffle_epoch += 1

            if dataset_size >= self.m:
                indices = self._shuffled_indices[self._pointer : self._pointer + self.m]
                self._pointer += self.m
            else:
                indices = []
                remaining = self.m
                while remaining > 0:
                    available = len(self._shuffled_indices) - self._pointer
                    if available <= 0:
                        g.manual_seed(self.seed + self._shuffle_epoch)
                        self._shuffled_indices = self._get_shuffled_indices(g)
                        self._pointer = 0
                        self._shuffle_epoch += 1
                        available = len(self._shuffled_indices)

                    take = min(remaining, available)
                    indices.extend(self._shuffled_indices[self._pointer : self._pointer + take])
                    self._pointer += take
                    remaining -= take

            repeated_indices = [idx for idx in indices for _ in range(self.k)]

            g.manual_seed(self.seed + self.epoch)
            shuffled_indices = torch.randperm(len(repeated_indices), generator=g).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]

            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])

            self.epoch += 1
            yield per_card_samples[self.rank]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def draw_mixed_batch(self, batch_size):
        """Draw k=1 distinct prompts per replica from the SAME saved queue."""
        batch_size = int(batch_size)
        if batch_size <= 0 or len(self.dataset) < batch_size * self.num_replicas:
            raise ValueError("mixed prompt batch requires enough distinct dataset entries")
        previous = self.batch_size, self.k, self.total_samples, self.m
        try:
            self.batch_size, self.k = batch_size, 1
            self.total_samples = self.m = batch_size * self.num_replicas
            return next(iter(self))
        finally:
            self.batch_size, self.k, self.total_samples, self.m = previous

    def state_dict(self):
        """Return all mutable state needed to continue the prompt stream."""
        return {
            "version": 1,
            "epoch": int(self.epoch),
            "pointer": int(self._pointer),
            "shuffle_epoch": int(self._shuffle_epoch),
            "shuffled_indices": (
                None
                if self._shuffled_indices is None
                else list(self._shuffled_indices)
            ),
        }

    def load_state_dict(self, state):
        """Restore a sampler state and reject incompatible stream settings."""
        if not isinstance(state, dict) or int(state.get("version", -1)) != 1:
            raise ValueError("unsupported prompt sampler state")
        shuffled_indices = state.get("shuffled_indices")
        if shuffled_indices is not None:
            shuffled_indices = [int(index) for index in shuffled_indices]
            dataset_size = len(self.dataset)
            if len(shuffled_indices) != dataset_size:
                raise ValueError(
                    "prompt sampler state has the wrong dataset size: "
                    f"{len(shuffled_indices)} != {dataset_size}"
                )
            if any(index < 0 or index >= dataset_size for index in shuffled_indices):
                raise ValueError("prompt sampler state contains an invalid index")
        pointer = int(state.get("pointer", 0))
        if pointer < 0 or (
            shuffled_indices is not None and pointer > len(shuffled_indices)
        ):
            raise ValueError("prompt sampler state has an invalid pointer")
        self.epoch = int(state.get("epoch", 0))
        self._pointer = pointer
        self._shuffle_epoch = int(state.get("shuffle_epoch", 0))
        self._shuffled_indices = shuffled_indices

    def get_progress(self):
        dataset_size = len(self.dataset)
        return self._pointer, dataset_size, self._shuffle_epoch - 1


DATASET_REGISTRY = {
    "text": TextPromptDataset,
    "general_ocr": TextPromptDataset,
    "geneval": GenevalPromptDataset,
}
