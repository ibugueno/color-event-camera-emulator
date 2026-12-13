"""Persistent FLAVR inference with the original pretrained architecture."""

from pathlib import Path
import inspect

import torch
import torch.nn.functional as F

from .checkpoints import CHECKPOINTS, digest
from .flavr.FLAVR_arch import UNet_3D_3D


class FLAVR:
    def __init__(self, checkpoint: Path, factor: int, device: str = "cpu", *,
                 spatial_policy: str = "pad", synchronize: bool = False):
        if factor not in (2, 4, 8):
            raise ValueError("FLAVR factor must be 2, 4 or 8")
        if spatial_policy not in ("pad", "crop"):
            raise ValueError("FLAVR spatial policy must be pad or crop")
        self.factor = factor
        self.device = torch.device(device)
        self.spatial_policy = spatial_policy
        self.synchronize = synchronize
        self.warmed_shapes = set()
        self.model = UNet_3D_3D("unet_18", 4, factor - 1)
        # PyTorch 1.12 has no restricted loader. Allow its legacy reader only
        # for the exact checkpoints recovered from the paper.
        if "weights_only" in inspect.signature(torch.load).parameters:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        elif digest(checkpoint) == CHECKPOINTS[factor][1]:
            payload = torch.load(checkpoint, map_location="cpu")
        else:
            raise ValueError("This PyTorch version requires a verified legacy checkpoint")
        self.model.load_state_dict({
            key.removeprefix("module."): value
            for key, value in payload["state_dict"].items()
        })
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def warmup(self, height: int, width: int, passes: int = 2):
        """Compile kernels and validate one fixed shape before streaming."""
        if min(height, width, passes) < 1:
            raise ValueError("Warm-up dimensions and passes must be positive")
        frame = torch.zeros((3, height, width), device=self.device)
        shape = (height, width)
        output = None
        for _ in range(passes):
            output = self((frame, frame, frame, frame))
        if len(output) != self.factor - 1 or any(item.shape != frame.shape for item in output):
            raise RuntimeError("FLAVR warm-up produced an invalid output shape")
        if self.device.type == "cuda":
            # Warm-up is the one intentional synchronization point. It surfaces
            # a bad kernel before the acquisition thread owns live buffers.
            torch.cuda.synchronize(self.device)
        self.warmed_shapes.add(shape)
        return output

    @torch.inference_mode()
    def __call__(self, frames):
        """Accept four normalized RGB CHW tensors and return the middle interval."""
        if len(frames) != 4:
            raise ValueError("FLAVR requires four consecutive RGB frames")
        if any(frame.ndim != 3 or frame.shape != frames[0].shape for frame in frames):
            raise ValueError("FLAVR frames must have one equal CHW shape")
        height, width = frames[0].shape[-2:]
        if self.spatial_policy == "pad":
            model_height = height + (-height % 8)
            model_width = width + (-width % 8)
            inputs = [frame.to(self.device).contiguous().unsqueeze(0) for frame in frames]
            padding = (0, model_width - width, 0, model_height - height)
            if any(padding):
                inputs = [F.pad(frame, padding, mode="replicate") for frame in inputs]
        else:
            model_height = height - height % 8
            model_width = width - width % 8
            if min(model_height, model_width) < 8:
                raise ValueError("crop spatial policy requires dimensions of at least 8")
            inputs = [frame[..., :model_height, :model_width].to(self.device)
                      .contiguous().unsqueeze(0) for frame in frames]
        if self.spatial_policy == "pad":
            outputs = tuple(frame[0, :, :height, :width] for frame in self.model(inputs))
        else:
            outputs = tuple(frame[0, :, :model_height, :model_width]
                            for frame in self.model(inputs))
        if self.spatial_policy == "crop" and (model_height != height or model_width != width):
            padding = (0, width - model_width, 0, height - model_height)
            outputs = tuple(F.pad(frame, padding, mode="replicate") for frame in outputs)
        if self.synchronize and self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        return outputs
