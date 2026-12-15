"""DCE-Net: the neural network that predicts the brightness curves."""
import torch
import torch.nn as nn


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_weights(module):
    if isinstance(module, nn.Conv2d):
        module.weight.data.normal_(0.0, 0.02)


class DCENet(nn.Module):
    """Seven convolution layers with skip connections.

    For every pixel it predicts `iterations` curve values per color channel
    (alpha, between -1 and 1). The curve LE(I) = I + alpha * I * (1 - I) is then
    applied `iterations` times in a row to brighten the photo.
    """

    def __init__(self, iterations=8, channels=32):
        super().__init__()
        self.iterations = iterations
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(3, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv4 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv5 = nn.Conv2d(channels * 2, channels, 3, 1, 1)
        self.conv6 = nn.Conv2d(channels * 2, channels, 3, 1, 1)
        self.conv7 = nn.Conv2d(channels * 2, 3 * iterations, 3, 1, 1)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        x5 = self.relu(self.conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], dim=1)))
        alphas = torch.tanh(self.conv7(torch.cat([x1, x6], dim=1)))

        enhanced = x
        for alpha in torch.split(alphas, 3, dim=1):
            enhanced = enhanced + alpha * enhanced * (1 - enhanced)
        return enhanced, alphas
