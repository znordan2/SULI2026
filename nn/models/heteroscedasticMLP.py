import torch
import torch.nn as nn

_ACTIVATIONS = {'relu' : nn.ReLU, 'leaky_relu' : nn.LeakyReLU, 'tanh': nn.Tanh, 'gelu' : nn.GELU}

class heteroscedasticMLP(nn.Module):
    def __init__(self, input_dim, output_dim = 2, hidden_dims = (64,32), dropout = 0.01, activation = 'relu'):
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
        out = self.network(x)
        mu = out[:, 0:1] ; log_var = out[:, 1:2]
        log_var = torch.clamp(log_var, min = -10, max = 10)
        return (mu, log_var)