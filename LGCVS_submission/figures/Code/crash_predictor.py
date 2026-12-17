# models/crash_predictor.py
import torch
import torch.nn as nn

class CrashPredictor(nn.Module):
    def __init__(self):
        super(CrashPredictor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(12, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)
