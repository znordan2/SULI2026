import torch
import models
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
trained_model_run = os.path.join('trained_models', 'run_20260708_170333')
with open(os.path.join(trained_model_run, 'metadata.json')) as f:
    metadata = json.load(f)
model_name = metadata['model_name']
data_run = metadata['data_run']
model_kwargs = metadata['model_kwargs']
train_losses = metadata['train_losses']
val_losses = metadata['val_losses']
test_loss = metadata['test_loss']
best_model = os.path.join(trained_model_run, 'best_model.pt')

model = models.get_model(model_name, **model_kwargs)
model.load_state_dict(torch.load((best_model)))

prepared_data_path = os.path.join('prepared_data', data_run)
data_npz = np.load(os.path.join(prepared_data_path, 'data.npz'))
X_test = torch.from_numpy(data_npz['X_test']).float()
y_test = torch.from_numpy(data_npz['y_test']).unsqueeze(1).float()

model.eval()
with torch.no_grad():
    model_pred = model(X_test)

model_pred = model_pred.squeeze().numpy()
y_test = y_test.squeeze().numpy()
residuals = model_pred - y_test
mae = np.mean(np.abs(residuals))
rmse = np.sqrt(np.mean(residuals**2))
bias = np.mean(residuals)

ss_res = np.sum(residuals **2)
ss_tot = np.sum((y_test - np.mean(y_test))**2)
r2 = 1 - ss_res / ss_tot

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"Bias: {bias:.4f}")
print(f"R2:   {r2:.4f}")

plot_save_dir = os.path.join(trained_model_run, 'plots')
os.makedirs(plot_save_dir, exist_ok=True)
fig, ax = plt.subplots()
ax.scatter(y_test, model_pred, alpha = 0.3, color = 'red')
lims = [min(y_test.min(), model_pred.min()), max(y_test.max(), model_pred.max())]
ax.plot(lims, lims, 'k--')
ax.set_xlabel(r'True $Z_{eff}$'); ax.set_ylabel(r'Predicted $Z_{eff}$')
fig.savefig(os.path.join(plot_save_dir, 'predicted_vs_true_scatter.png'))

fig, ax = plt.subplots()
ax.scatter(y_test, residuals, alpha = 0.3, color = 'red')
ax.axhline(0, color = 'k', linestyle= '--')
ax.set_xlabel(r'True $Z_{eff}$'); ax.set_ylabel(r'Residual ($y* - y$)')
fig.savefig(os.path.join(plot_save_dir, 'residuals_vs_true.png'))

fig,ax = plt.subplots()
epoch_count = len(train_losses)
ax.xaxis.set_major_locator(MaxNLocator(integer = True))
ax.plot(np.array(range(epoch_count)) + 1,train_losses, label = 'Train', color = 'k')
ax.plot(np.array(range(epoch_count)) + 1, val_losses, label = 'Val', color = 'r')
ax.set_xlabel('Epoch') ; ax.set_ylabel('MSE Loss') ; ax.legend()
fig.savefig(os.path.join(plot_save_dir, 'train_val_loss_curve.png'))



