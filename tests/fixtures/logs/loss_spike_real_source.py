"""Records loss_spike_data_real.log and loss_spike_lr_real.log: one bad epoch each.

    python loss_spike_real_source.py data > loss_spike_data_real.log
    python loss_spike_real_source.py lr > loss_spike_lr_real.log

A small MLP on scikit-learn's digits, on a CPU, with a loop that prints its own
lines. At epoch 18 one thing goes wrong and is right again at epoch 19:

    data  the training images arrive unscaled, 0 to 16 instead of 0 to 1, as a shard
          that skipped its preprocessing would
    lr    the learning rate is 60 times what it should be

Nothing about the numbers is arranged beyond that: they are what the model did.
"""

import sys

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

EPOCHS = 30
BAD_EPOCH = 18
WRONG = sys.argv[1]
if WRONG not in {"data", "lr"}:
    raise SystemExit(__doc__)

torch.manual_seed(7)
images, labels = load_digits(return_X_y=True)
images = images / 16.0
x_train, x_val, y_train, y_val = (
    torch.tensor(part, dtype=torch.float32 if part.ndim == 2 else torch.long)
    for part in train_test_split(images, labels, test_size=0.25, random_state=0, stratify=labels)
)
model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(1, EPOCHS + 1):
    model.train()
    bad = epoch == BAD_EPOCH
    scale = 16.0 if bad and WRONG == "data" else 1.0
    optimizer.param_groups[0]["lr"] = 0.05 * (60.0 if bad and WRONG == "lr" else 1.0)
    total = 0.0
    batches = torch.randperm(len(x_train)).split(32)
    for batch in batches:
        optimizer.zero_grad()
        loss = loss_fn(model(x_train[batch] * scale), y_train[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
    model.eval()
    with torch.no_grad():
        out = model(x_val)
        val_loss = loss_fn(out, y_val).item()
        accuracy = (out.argmax(1) == y_val).float().mean().item()
    print(
        f"Epoch {epoch}/{EPOCHS} - train_loss: {total / len(batches):.4f}"
        f" - val_loss: {val_loss:.4f} - val_accuracy: {accuracy:.4f}",
        flush=True,
    )
