"""Run a PyTorch export or a previously registered TorchScript model."""

from pathlib import Path

import numpy as np

from serving.tensor import Deployment, Runner


def torch_runner(spec: Deployment, artifact: Path) -> Runner:
    import torch

    device = torch.device(spec.device)
    if artifact.suffix.lower() == ".pt2":
        model = torch.export.load(artifact).module().to(device)
    else:
        model = torch.jit.load(str(artifact), map_location=device).eval()

    def run(batch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            output = model(torch.from_numpy(batch).to(device))
            return output.detach().cpu().numpy()

    return run
