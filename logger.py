"""Unified logger for console and optional W&B logging."""

from __future__ import annotations

from typing import Any

import numpy as np


class UnifiedLogger:
    def __init__(self, use_wandb: bool = False, wandb_module=None, print_enabled: bool = True):
        self.use_wandb = bool(use_wandb) and wandb_module is not None
        self.wandb = wandb_module
        self.print_enabled = print_enabled

    def _to_wandb_image(self, value: Any, key: str):
        if isinstance(value, str):
            return self.wandb.Image(value, caption=key)
        return self.wandb.Image(value, caption=key)

    def step(self, data: dict[str, dict[str, Any]] | None, step: int | None = None) -> None:
        if not data:
            return

        graph = data.get("Graph", {})
        image = data.get("Image", {})
        audio = data.get("Audio", {})
        printable = data.get("Print", {})

        if self.use_wandb:
            if graph:
                self.wandb.log(graph, step=step)
            if image:
                wandb_images = {key: self._to_wandb_image(value, key) for key, value in image.items()}
                self.wandb.log(wandb_images, step=step)
            if audio:
                wandb_audio = {
                    key: self.wandb.Audio(value, caption=key, sample_rate=16000) for key, value in audio.items()
                }
                self.wandb.log(wandb_audio, step=step)

        if self.print_enabled and printable:
            pieces = [f"{key}={value}" for key, value in printable.items()]
            print(" | ".join(pieces))

    def close(self) -> None:
        return
