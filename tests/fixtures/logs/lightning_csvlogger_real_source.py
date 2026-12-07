"""A real PyTorch Lightning run with a `CSVLogger`: its console and its file.

A small MLP classifying points from four seeded Gaussian clusters (made with
torch, nothing downloaded), 8 epochs on CPU. The training loss is logged each
epoch and the validation loss and accuracy after each validation pass, all on
the progress bar, and `CSVLogger` writes them to `metrics.csv`. One run writes
both, so the two can be held to each other.

    Needs:  pip install pytorch-lightning torch
    Run:    python lightning_csvlogger_real_source.py > lightning_csvlogger_real.log 2>&1
            (writes csv/version_0/metrics.csv; kept as lightning_csvlogger_real.csv)

Run from a neutral folder. Neither file is edited afterwards.
"""

from __future__ import annotations

import logging
import warnings

import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import CSVLogger
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Lightning's warnings name the files that raised them; a fixture carries no
# machine paths.
warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

pl.seed_everything(7, workers=True)


def clusters(n: int, generator: torch.Generator) -> TensorDataset:
    centres = torch.tensor([[2.0, 2.0], [-2.0, 2.0], [-2.0, -2.0], [2.0, -2.0]])
    labels = torch.randint(0, 4, (n,), generator=generator)
    points = centres[labels] + 1.6 * torch.randn(n, 2, generator=generator)
    return TensorDataset(points, labels)


class Classifier(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 4))

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], _: int) -> torch.Tensor:
        x, y = batch
        loss = nn.functional.cross_entropy(self.net(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], _: int) -> None:
        x, y = batch
        logits = self.net(x)
        self.log("val_loss", nn.functional.cross_entropy(logits, y), prog_bar=True)
        self.log("val_acc", (logits.argmax(1) == y).float().mean(), prog_bar=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.05)


generator = torch.Generator().manual_seed(7)
train = DataLoader(clusters(2000, generator), batch_size=64, shuffle=True)
val = DataLoader(clusters(500, generator), batch_size=250)
trainer = pl.Trainer(
    max_epochs=8,
    accelerator="cpu",
    devices=1,
    logger=CSVLogger(".", name="csv", version=0),
    enable_checkpointing=False,
    enable_model_summary=False,
)
trainer.fit(Classifier(), train, val)
