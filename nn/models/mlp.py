import torch.nn as nn

_ACTIVATIONS = {'relu' : nn.ReLU, 'leaky_relu' : nn.LeakyReLU, 'tanh': nn.Tanh, 'gelu' : nn.GELU}

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims = (64,32), dropout = 0.15, activation = 'relu'):
        super().__init__()
        activation_cls = _ACTIVATIONS[activation.lower()]
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(activation_cls())
            layers.append(nn.Dropout(p = dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)