from .mlp import MLP
from .heteroscedasticMLP import heteroscedasticMLP
registry_dict = {
    'mlp': MLP,
    'heteroscedastic_mlp' : heteroscedasticMLP
}

def get_model(name, **kwargs):
    name = name.lower()
    check = name in registry_dict
    if check:
        model = registry_dict[name](**kwargs)
        return model
    else:
        raise ValueError(f" Unknown model '{name}'. Known models: {list(registry_dict.keys())}")