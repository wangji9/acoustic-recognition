"""Residual reconstruction with a learned synchronized far-microphone reference."""

from torch import nn


class NoiseReferenceAE(nn.Module):
    def __init__(self, bands, bottleneck, reference):
        super().__init__()
        self.reference = reference
        self.project_noise = None
        if reference != "none":
            self.project_noise = nn.Sequential(nn.Linear(bands, 128), nn.GELU(), nn.Linear(128, bands))
        self.reconstruct = nn.Sequential(
            nn.Linear(bands, 128), nn.GELU(), nn.Linear(128, bottleneck),
            nn.Linear(bottleneck, 128), nn.GELU(), nn.Linear(128, bands),
        )

    def errors(self, features):
        near = features[:, 0]
        if self.project_noise is None:
            reconstruction = self.reconstruct(near)
            return (reconstruction - near).square().mean(-1), None
        far = features[:, 1]
        if self.reference == "shifted":
            far = far.roll(far.shape[1] // 2, dims=1)
        expected = self.project_noise(far)
        residual = near - expected.detach()
        reconstruction = self.reconstruct(residual)
        return (reconstruction - residual).square().mean(-1), (expected - near).square().mean()

    def scores(self, features):
        reconstruction, _ = self.errors(features)
        return reconstruction.topk(k=4, dim=1).values.mean(dim=1)
