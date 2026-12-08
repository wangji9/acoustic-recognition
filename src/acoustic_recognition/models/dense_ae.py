import torch
from torch import nn


class DenseAE(nn.Module):
    def __init__(self, features, bottleneck):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(features, 128), nn.ReLU(),
            nn.Linear(128, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, 128), nn.ReLU(),
            nn.Linear(128, features),
        )

    def forward(self, features):
        return self.network(features)

    def scores(self, features):
        return (self(features) - features).square().mean(dim=1)


@torch.inference_mode()
def predict(model, features, device):
    model.eval()
    return model.scores(torch.from_numpy(features).to(device)).cpu().numpy()
