"""SmallCNN definition (shared by training and cost measurement)."""
import torch.nn as nn

class SmallCNN(nn.Module):
    """4 x (conv3x3-BN-ReLU-maxpool) -> global average pool -> dropout -> linear."""
    def __init__(self, n_classes, channels, dropout):
        super().__init__(); layers, c_in = [], 1
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]; c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in, n_classes))
    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))
