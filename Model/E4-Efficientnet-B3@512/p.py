import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

out_dir = Path(__file__).resolve().parent / "Output"
h = pd.read_csv(out_dir / "history_seed42.csv")

fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

axes[0].plot(h.epoch, h.train_loss, label="train 42")
axes[0].plot(h.epoch, h.val_loss, "--", label="val 42")
axes[0].set(title="Loss", xlabel="Epoch", ylim=(0.2, 2.0))

axes[1].plot(h.epoch, h.train_acc, label="train 42")
axes[1].plot(h.epoch, h.val_acc, "--", label="val 42")
axes[1].set(title="Accuracy", xlabel="Epoch")

axes[2].plot(h.epoch, h.train_macro_f1, label="train 42")
axes[2].plot(h.epoch, h.val_macro_f1, "--", label="val 42")
axes[2].set(title="Macro-F1", xlabel="Epoch")

for ax in axes:
    ax.legend()
    ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(out_dir / "training_curves_clean.png", dpi=200)
plt.close(fig)