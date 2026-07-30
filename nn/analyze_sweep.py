import json
import pandas as pd
import os
sweep = 'sweep_20260723_162848'
with open(os.path.join('sweeps', sweep + '.json')) as f:
    sweep_result = json.load(f)
df = pd.json_normalize(sweep_result)
df = df.sort_values('rmse', ascending= True)
print(df[['model_kwargs.hidden_dims', 'model_kwargs.dropout',
          'model_kwargs.activation', 'lr', 'weight_decay', 'rmse', 'r2', 'run_dir']].head(10))

print()

for param in ['model_kwargs.dropout', 'model_kwargs.activation']:
    print(df.groupby(param)['rmse'].agg(['mean', 'std', 'count']))

print()

best = df.iloc[0]
print(f"Best model (lowest RMSE={best['rmse']:.4f}, run_dir={best['run_dir']}):")
print(best.to_string())
