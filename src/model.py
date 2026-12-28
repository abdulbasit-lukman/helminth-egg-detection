import torch
from torch import nn

class EggCNN(nn.Module):
    """Lightweight CNN (~150k params) for low-cost hardware / CPU training."""
    def __init__(self, n_classes=11, dropout=0.35):
        super().__init__()
        def block(cin, cout, stride=1):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3,24,stride=2), block(24,48), block(48,96), block(96,96))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(96, n_classes))
    def forward(self, x):
        return self.head(self.features(x))
