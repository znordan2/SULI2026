import torch
import torch.nn as nn

_ACTIVATIONS = {'relu' : nn.ReLU, 'leaky_relu' : nn.LeakyReLU, 'tanh': nn.Tanh, 'gelu' : nn.GELU}

class heteroscedasticMLP(nn.Module):
    """MLP predicting (mu, log_var), for use with nn.GaussianNLLLoss.

    log_var is clamped because Gaussian NLL can always reduce its loss on a
    hard row by inflating the variance instead of fixing the mean, and nothing
    else bounds it. The default upper bound of 2 caps sigma at exp(1) ~ 2.7,
    already ~12x the residual spread on real Zeff -- the previous bound of 10
    allowed sigma up to exp(5) ~ 148, and runs were reaching 70, which is not
    an uncertainty estimate but a runaway. Such rows also read as z ~ 0 in
    validate_real's outlier scoring, so they are silently exempt from ever
    being flagged as confidently wrong however bad the prediction is.
    """

    def __init__(self, input_dim, output_dim = 2, hidden_dims = (64,32), dropout = 0.01,
                 activation = 'relu', log_var_min = -10.0, log_var_max = 2.0):
        super().__init__()
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max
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
        log_var = torch.clamp(log_var, min = self.log_var_min, max = self.log_var_max)
        return (mu, log_var)