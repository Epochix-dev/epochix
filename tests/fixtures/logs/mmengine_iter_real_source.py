"""MMEngine's getting-started example, counted in iterations, console output kept.

The same model, metric and data as mmengine_real_source.py (MMEngine's "15
minutes to get started": a ResNet-18 in a `BaseModel`, an `Accuracy`
`BaseMetric` returning `dict(accuracy=100 * correct / size)`, scikit-learn's
handwritten digits as an image folder), run by iterations instead of epochs,
the way MMEngine's documentation sets up an iteration-based run
(tutorials/runner, "Iteration-based"): `train_cfg=dict(by_epoch=False,
max_iters=320, val_interval=64)`, the logger and checkpoint hooks counting
iterations, and `log_processor=dict(by_epoch=False)`. After training,
`runner.test()` runs the test loop on the validation folder, so the log ends
with the test loop's rows and result. On the GPU when there is one (the
recording's was), seeded (`randomness=dict(seed=3)`). MMEngine's logger
prints a row every 10 iterations and a validation result every 64.

    Needs:  pip install mmengine torch torchvision
    Run:    python mmengine_iter_real_source.py > mmengine_iter_real.log 2>&1

Run from a neutral folder: MMEngine prints its work directory.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision
from mmengine.evaluator import BaseMetric
from mmengine.model import BaseModel
from mmengine.runner import Runner
from torch.optim import SGD
from torchvision import transforms


class MMResNet18(BaseModel):
    def __init__(self) -> None:
        super().__init__()
        self.resnet = torchvision.models.resnet18(num_classes=10)

    def forward(self, imgs: torch.Tensor, labels: torch.Tensor, mode: str) -> object:
        x = self.resnet(imgs)
        if mode == "loss":
            return {"loss": F.cross_entropy(x, labels)}
        elif mode == "predict":
            return x, labels


class Accuracy(BaseMetric):
    def process(self, data_batch: object, data_samples: tuple) -> None:
        score, gt = data_samples
        self.results.append(
            {
                "batch_size": len(gt),
                "correct": (score.argmax(dim=1) == gt).sum().cpu(),
            }
        )

    def compute_metrics(self, results: list) -> dict:
        total_correct = sum(item["correct"] for item in results)
        total_size = sum(item["batch_size"] for item in results)
        return dict(accuracy=100 * total_correct / total_size)


norm = dict(mean=[0.491, 0.482, 0.447], std=[0.202, 0.199, 0.201])
to_tensor = transforms.Compose(
    [transforms.Resize(32), transforms.ToTensor(), transforms.Normalize(**norm)]
)
train_dataloader = dict(
    batch_size=32,
    dataset=torchvision.datasets.ImageFolder("digits/train", transform=to_tensor),
    sampler=dict(type="DefaultSampler", shuffle=True),
    collate_fn=dict(type="default_collate"),
)
val_dataloader = dict(
    batch_size=32,
    dataset=torchvision.datasets.ImageFolder("digits/val", transform=to_tensor),
    sampler=dict(type="DefaultSampler", shuffle=False),
    collate_fn=dict(type="default_collate"),
)

runner = Runner(
    model=MMResNet18(),
    work_dir="./work_dir",
    train_dataloader=train_dataloader,
    optim_wrapper=dict(optimizer=dict(type=SGD, lr=0.001, momentum=0.9)),
    train_cfg=dict(by_epoch=False, max_iters=320, val_interval=64),
    val_dataloader=val_dataloader,
    val_cfg=dict(),
    val_evaluator=dict(type=Accuracy),
    test_dataloader=val_dataloader,
    test_cfg=dict(),
    test_evaluator=dict(type=Accuracy),
    default_hooks=dict(
        logger=dict(type="LoggerHook", log_metric_by_epoch=False),
        checkpoint=dict(type="CheckpointHook", by_epoch=False, interval=64),
    ),
    log_processor=dict(by_epoch=False),
    randomness=dict(seed=3),
    launcher="none",
)
runner.train()
runner.test()
