import torch
import torch.optim as optim
import torch.nn as nn

import torch
import torch.nn as nn

import numpy as np



class SRMConv2d(nn.Module):
    def __init__(self, kernel_path=None, trainable=True):
        super().__init__()

        from pathlib import Path
        kernel_path = Path(kernel_path) if kernel_path is not None else Path(__file__).with_name("SRM_Kernels.npy")
        kernels = np.load(kernel_path).astype(np.float32)
        if kernels.shape not in ((30, 1, 5, 5), (30, 5, 5), (5, 5, 1, 30)):
            raise ValueError(f"Unexpected SRM kernel shape: {kernels.shape}")

        print("SRM kernels shape:", kernels.shape)
        print("First SRM filter:\n", kernels[0])
        # Делаем формат подходящий pytorch
        if kernels.shape == (30, 5, 5):
            kernels = kernels[:, None, :, :]
        elif kernels.shape == (5, 5, 1, 30):
            kernels = np.transpose(kernels, (3, 2, 0, 1))

        self.weight = nn.Parameter(
            torch.from_numpy(kernels.copy()),
            requires_grad=trainable
            )

    def forward(self, x):
        return nn.functional.conv2d(
            x, 
            self.weight,
            bias=None,
            stride=1,
            padding=0
            )

class TLU(nn.Module):
    def __init__(self, T=3):
        super().__init__()
        self.T = T
    
    def forward(self, x):
        return torch.clamp(
            x,
            min=-self.T,
            max=self.T
        )
"""
class YeNet(nn.Module):
    def __init__(self, kernel_path=None, T=3, trainable=True):
        super().__init__()

        self.sequential = nn.Sequential(
            # HPF, Precompiling
            SRMConv2d(kernel_path, trainable),# => 30 * 252 * 252
            TLU(T),

            # FEATURE EXTRACTIONS
            nn.Conv2d(30, 30, kernel_size=3), # => 30 * 250 * 250
            #nn.BatchNorm2d(30),
            nn.ReLU(),

            nn.Conv2d(30, 30, kernel_size=3),
            #nn.BatchNorm2d(30),
            nn.ReLU(),
            
            nn.Conv2d(30, 30, kernel_size=3), # minus 2
            #nn.BatchNorm2d(30),
            nn.AvgPool2d(2), # => 30 * 123 * 123



            nn.Conv2d(30, 32, kernel_size=5), # minus 4 to h, w
            #nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=2), # => 32 * 59 * 59

            nn.Conv2d(32, 32, kernel_size=5),
            #nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=2), # => 32 * 27 * 27

            nn.Conv2d(32, 32, kernel_size=5, stride=1),
            #nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=2), # => 32 * 11 * 11


            nn.Conv2d(32, 16, kernel_size=3, stride=1), # => 32 * 9 * 9
            #nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.Conv2d(16, 16, kernel_size=3, stride=3), # => 16 * 3 * 3
            #nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten()
        )
        

        self.linear = nn.Linear(16 * 3 * 3, 2)
        self.reset_parameters()

    def forward(self, x):
        return self.linear(self.sequential(x))

    def reset_parameters(self):
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.constant_(mod.bias, 0.2)
            elif isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, 0, 0.01)
                nn.init.zeros_(mod.bias)


if __name__ == "__main__":
    # Создаем фейковый файл с ядрами для теста, если его нет
    import os

    if not os.path.exists("SRM_Kernels.npy"):
        np.save("SRM_Kernels.npy", np.random.randn(30, 5, 5))

    model = YeNet(trainable=True)
    dummy_input = torch.randn(1, 1, 256, 256)  # Batch=1, Grayscale, 256x256
    output = model(dummy_input)
    print(f"Выходная размерность: {output.shape}") 
"""

class YeNet(nn.Module):
    def __init__(self, kernel_path=None, T=3, trainable=True):
        super().__init__()

        self.sequential = nn.Sequential(
            # SRM preprocessing
            SRMConv2d(kernel_path, trainable),
            TLU(T),

            # Block 1
            nn.Conv2d(30, 30, kernel_size=3),
            #nn.BatchNorm2d(30),
            nn.ReLU(),

            # Block 2
            nn.Conv2d(30, 30, kernel_size=3),
            #nn.BatchNorm2d(30),
            nn.ReLU(),

            # Block 3
            nn.Conv2d(30, 30, kernel_size=3),
            #nn.BatchNorm2d(30),
            nn.ReLU(),
            nn.AvgPool2d(2),

            # Block 4
            nn.Conv2d(30, 32, kernel_size=5),
            #nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=2),

            # Block 5
            nn.Conv2d(32, 32, kernel_size=5),
            #nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=2),

            # Block 6
            nn.Conv2d(32, 32, kernel_size=5),
            #nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=2),

            # Block 7
            nn.Conv2d(32, 16, kernel_size=3),
            #nn.BatchNorm2d(16),
            nn.ReLU(),

            # Block 8
            nn.Conv2d(16, 16, kernel_size=3, stride=3),
            #nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten()
        )

        self.linear = nn.Linear(16 * 3 * 3, 2)
        self.reset_parameters()

    def forward(self, x):
        return self.linear(self.sequential(x))

    def reset_parameters(self):
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.xavier_uniform_(mod.weight)

                if mod.bias is not None:
                    nn.init.constant_(mod.bias, 0.2)

            elif isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, 0, 0.01)
                nn.init.zeros_(mod.bias)