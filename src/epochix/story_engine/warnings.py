from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from epochix.models import Counter, Warning
from epochix.story_engine.messages import message
from epochix.story_engine.narrator import _display_metric
from epochix.story_engine.steadiness import UNSTEADY_WINDOW, Swing, unsteady

WarningKind = Literal[
    "overfit",
    "overfit_cleared",
    "plateau",
    "plateau_cleared",
    "divergence",
    "divergence_cleared",
    "loss_spike",
    "loss_spike_cleared",
    "lr_drop",
]

_OVERFIT_WINDOW = 3  # val_loss must rise for N consecutive epochs
_PLATEAU_WINDOW = 5  # <1% improvement over N epochs
_PLATEAU_DELTA = 0.01
# Divergence measured against the best loss seen, not just the previous epoch.
# A run that doubles every epoch never trips a single-step 10x rule, yet 3.59 ->
# 2881 over eight epochs is the textbook picture of a diverging optimiser. The
# gradual case is also the common one: a loss usually explodes over several
# epochs before it finally prints `nan`, and `nan` itself never reaches this
# detector because the log parser will not read a non-numeric value.
_DIVERGE_GROWTH = 10.0
# A spike: one reading above this many times the highest of the readings just
# before it. Short of a divergence, and until it was looked for nothing said a
# word about it: a run that lost two thirds of its accuracy to one epoch at a
# bad learning rate (loss_spike_lr_real.log, 0.25 -> 2.43) was under the 10x
# rule. The highest of several, not the reading before, so that a lucky low
# reading does not make the next ordinary one a spike. Measured over every
# train and validation loss in the corpus, no steady one exceeds 1.27 times.
_SPIKE_GROWTH = 1.5
_SPIKE_WINDOW = 5
# A learning rate below this share of the one before it was cut by a schedule.
_LR_DROP_RATIO = 0.6

_CLEARED = "_cleared"


def loss_text(value: float) -> str:
    """A loss as a warning quotes it: four significant figures, any magnitude."""
    return f"{value:.4g}"


def standing_warnings(warnings: Iterable[Warning]) -> list[Warning]:
    """The warnings still in force once every withdrawal has been applied.

    A `<kind>_cleared` warning is not one to show: it withdraws the `<kind>`
    warnings before it. The dashboard's store does the same as frames arrive.
    """
    standing: list[Warning] = []
    for warning in warnings:
        if warning.kind.endswith(_CLEARED):
            withdrawn = warning.kind[: -len(_CLEARED)]
            standing = [w for w in standing if w.kind != withdrawn]
        elif all(w.message != warning.message for w in standing):
            standing.append(warning)
    return standing


@dataclass
class WarningDetector:
    """Stateful detector for training pathologies."""

    locale: str = "en"
    _train_losses: deque[float] = field(default_factory=lambda: deque(maxlen=10), init=False)
    _val_losses: deque[float] = field(default_factory=lambda: deque(maxlen=10), init=False)
    _primary: deque[float] = field(default_factory=lambda: deque(maxlen=10), init=False)
    _lr_prev: float | None = field(default=None, init=False)
    _best_train_loss: float | None = field(default=None, init=False)
    _best_val_loss: float | None = field(default=None, init=False)
    # The best validation loss when the overfit warning fired. Beating it later
    # disproves the warning; see the overfit block below.
    _overfit_mark: float | None = field(default=None, init=False)
    # The best training loss when the divergence warning fired. Beating it later
    # disproves the warning; see the divergence block below.
    _divergence_mark: float | None = field(default=None, init=False)
    # The highest training loss before the current reading.
    _high_train_loss: float | None = field(default=None, init=False)
    # The reading a standing divergence warning was raised on and the highest
    # reading before it, while the warning rests on one reading's jump.
    _divergence_at: tuple[float, float | None] | None = field(default=None, init=False)
    # The loss a standing spike warning is about, and the highest of the
    # readings before the jump: back at it, the jump did not last.
    _spike_mark: tuple[str, float] | None = field(default=None, init=False)
    # How many readings of each loss have been looked at for a spike.
    _spike_seen: dict[str, int] = field(default_factory=dict, init=False)
    _fired: set[str] = field(default_factory=set, init=False)
    # Every reading of the primary metric so far, as its first, lowest and
    # highest: "progress has slowed" presupposes progress, and a metric that
    # has not moved since its first reading never made any.
    _primary_first: float | None = field(default=None, init=False)
    _primary_low: float | None = field(default=None, init=False)
    _primary_high: float | None = field(default=None, init=False)

    def note_undefined(self) -> None:
        """A metric stopped being a number: no later reading can withdraw that.

        `standing_warnings` withdraws by kind, so a `divergence_cleared` after
        this would take the NaN warning with it.
        """
        self._fired.add("divergence")
        self._divergence_mark = None
        self._divergence_at = None

    def _plateau_message(self, direction_known: bool) -> str:
        """Which plateau sentence the readings support.

        "Progress has slowed … may restart progress" presupposes progress. A
        metric that has moved less than the plateau threshold since its first
        reading never made any, and where nothing says which way the metric
        runs, movement is not progress: the recorded CatBoost run whose AUC is
        1.0 every round was told to lower its learning rate to "restart
        progress". There the warning states its measurement and nothing more.
        """
        first, low, high = self._primary_first, self._primary_low, self._primary_high
        unmoved = (
            first is not None
            and low is not None
            and high is not None
            and (high - low) / (abs(first) + 1e-9) < _PLATEAU_DELTA
        )
        return "warn_plateau" if direction_known and not unmoved else "warn_plateau_measured"

    def _spikes(self, name: str, readings: Sequence[float], epoch: float | None) -> list[Warning]:
        """A loss that jumped, and one that came back from its jump.

        Each reading once, in order. The first few are passed over: until
        `_SPIKE_WINDOW` readings stand before it, neither the reference nor
        whether the loss is a steady one can be told. An unsteady loss
        (steadiness.py) jumps as a matter of course, so none of its readings
        is a spike. One spike stands at a time, and none is raised beside a
        divergence, which already says it.
        """
        said: list[Warning] = []
        for i in range(self._spike_seen.get(name, 0), len(readings)):
            value = readings[i]
            if self._spike_mark is not None:
                marked, high = self._spike_mark
                if marked == name and value <= high:
                    self._spike_mark = None
                    said.append(
                        Warning(
                            kind="loss_spike_cleared",
                            epoch=epoch,
                            message=message(
                                f"warn_{name}_spike_cleared",
                                self.locale,
                                new=loss_text(value),
                                high=loss_text(high),
                            ),
                        )
                    )
                continue
            if i < _SPIKE_WINDOW or "divergence" in self._fired:
                continue
            high = max(readings[i - _SPIKE_WINDOW : i])
            if high <= 0 or value <= high * _SPIKE_GROWTH:
                continue
            if unsteady(readings[max(0, i + 1 - UNSTEADY_WINDOW) : i + 1]) is not None:
                continue
            self._spike_mark = (name, high)
            said.append(
                Warning(
                    kind="loss_spike",
                    epoch=epoch,
                    message=message(
                        f"warn_{name}_spike",
                        self.locale,
                        old=loss_text(readings[i - 1]),
                        new=loss_text(value),
                        high=loss_text(high),
                    ),
                )
            )
        self._spike_seen[name] = len(readings)
        return said

    def update(
        self,
        epoch: float | None,
        train_loss: float | None = None,
        val_loss: float | None = None,
        primary_value: float | None = None,
        lr: float | None = None,
        *,
        direction_known: bool = True,
        train_swing: Swing | None = None,
        counter: Counter | None = None,
        train_readings: Sequence[float] = (),
        val_readings: Sequence[float] = (),
    ) -> list[Warning]:
        warnings: list[Warning] = []

        if train_loss is not None:
            self._train_losses.append(train_loss)
        if val_loss is not None:
            self._val_losses.append(val_loss)
        if primary_value is not None:
            self._primary.append(primary_value)
            if math.isfinite(primary_value):
                if self._primary_first is None:
                    self._primary_first = primary_value
                if self._primary_low is None or primary_value < self._primary_low:
                    self._primary_low = primary_value
                if self._primary_high is None or primary_value > self._primary_high:
                    self._primary_high = primary_value

        # Divergence: the loss is NaN, jumped 10x in one reading, or climbed to
        # 10x its best. The ratios need a positive loss to mean anything: -5 ->
        # -6 is a falling loss, and it is also "greater than 10 x -5".
        #
        # "The reading before" and "its best" are references only when one
        # reading can be set against another. A loss printed per batch by a
        # diffusion trainer moves tenfold between neighbours as a matter of
        # course (steadiness.py), and its best is its luckiest batch: a
        # recorded LoRA run was warned four times and cleared three. For such
        # a loss (`train_swing`) the reference is the highest reading there
        # has been, which no run of luck moves; and a warning already raised
        # on one reading's jump is withdrawn unless it clears that bar too.
        if train_loss is not None:
            best = self._best_train_loss
            high = self._high_train_loss
            previous = self._train_losses[-2] if len(self._train_losses) >= 2 else None
            said: str | None = None
            mark = best
            if math.isnan(train_loss) or math.isinf(train_loss):
                self.note_undefined()
                warnings.append(
                    Warning(
                        kind="divergence",
                        epoch=epoch,
                        message=message(
                            "warn_nan",
                            self.locale,
                            metric=_display_metric("train_loss", self.locale),
                        ),
                    )
                )
            elif "divergence" in self._fired:
                at = self._divergence_at
                if (
                    train_swing is not None
                    and at is not None
                    and not (at[1] is not None and at[1] > 0 and at[0] > at[1] * _DIVERGE_GROWTH)
                ):
                    self._fired.discard("divergence")
                    self._divergence_mark = None
                    self._divergence_at = None
                    warnings.append(
                        Warning(
                            kind="divergence_cleared",
                            epoch=epoch,
                            message=message(
                                "warn_divergence_unsteady",
                                self.locale,
                                turns=str(train_swing.turns),
                                readings=str(train_swing.readings),
                                step=train_swing.step_text,
                            ),
                        )
                    )
            elif train_swing is not None:
                if high is not None and high > 0 and train_loss > high * _DIVERGE_GROWTH:
                    said = message(
                        "warn_above", self.locale, new=loss_text(train_loss), high=loss_text(high)
                    )
                    mark = high
            elif previous is not None and previous > 0 and train_loss > previous * _DIVERGE_GROWTH:
                said = message(
                    "warn_spike", self.locale, old=loss_text(previous), new=loss_text(train_loss)
                )
            elif best is not None and best > 0 and train_loss > best * _DIVERGE_GROWTH:
                said = message(
                    "warn_climb", self.locale, new=loss_text(train_loss), best=loss_text(best)
                )
            if said is not None:
                self._fired.add("divergence")
                self._divergence_mark = mark
                self._divergence_at = (train_loss, high)
                warnings.append(Warning(kind="divergence", epoch=epoch, message=said))

            # A loss that later beats its best from before the rise was not
            # diverging. The warning stood to the end of such a run, beside a
            # last reading that was its best. Withdraw it, and let it fire again
            # if it recurs. A loss that never gets back keeps its warning.
            mark = self._divergence_mark
            if mark is not None and train_loss < mark:
                self._fired.discard("divergence")
                self._divergence_mark = None
                self._divergence_at = None
                warnings.append(
                    Warning(
                        kind="divergence_cleared",
                        epoch=epoch,
                        message=message(
                            "warn_divergence_cleared",
                            self.locale,
                            new=loss_text(train_loss),
                            best=loss_text(mark),
                        ),
                    )
                )

            if math.isfinite(train_loss) and (
                self._best_train_loss is None or train_loss < self._best_train_loss
            ):
                self._best_train_loss = train_loss
            if math.isfinite(train_loss) and (
                self._high_train_loss is None or train_loss > self._high_train_loss
            ):
                self._high_train_loss = train_loss

        # A jump short of a divergence. Read from every reading rather than the
        # frame's latest, which is the same one twice when a frame arrives
        # between two readings of a loss.
        warnings += self._spikes("train_loss", train_readings, epoch)
        warnings += self._spikes("val_loss", val_readings, epoch)

        # Overfitting: val_loss rising while train_loss falling for N epochs
        if (
            len(self._val_losses) >= _OVERFIT_WINDOW
            and len(self._train_losses) >= _OVERFIT_WINDOW
            and "overfit" not in self._fired
        ):
            val_rising = all(
                self._val_losses[i] < self._val_losses[i + 1] for i in range(-_OVERFIT_WINDOW, -1)
            )
            train_falling = all(
                self._train_losses[i] > self._train_losses[i + 1]
                for i in range(-_OVERFIT_WINDOW, -1)
            )
            if val_rising and train_falling:
                self._fired.add("overfit")
                self._overfit_mark = self._best_val_loss
                warnings.append(
                    Warning(
                        kind="overfit",
                        epoch=epoch,
                        message=message("warn_overfit", self.locale, counter),
                    )
                )

        # A validation loss that later beats its best from before the rise was
        # a blip, not memorising. A ResNet-18 on CIFAR-10 rose 0.862 -> 0.867 ->
        # 1.229 during its learning-rate warm-up, fell to a new best the next
        # epoch and kept falling to its lowest at the last one — while the
        # dashboard still told the reader to "stop at the best validation
        # epoch". Withdraw the warning, and let it fire again if it recurs.
        if (
            val_loss is not None
            and self._overfit_mark is not None
            and "overfit" in self._fired
            and val_loss < self._overfit_mark
        ):
            self._fired.discard("overfit")
            self._overfit_mark = None
            warnings.append(
                Warning(
                    kind="overfit_cleared",
                    epoch=epoch,
                    message=message("warn_overfit_cleared", self.locale),
                )
            )
        if (
            val_loss is not None
            and math.isfinite(val_loss)
            and (self._best_val_loss is None or val_loss < self._best_val_loss)
        ):
            self._best_val_loss = val_loss

        # Plateau: the primary metric moved less than 1% over the last N
        # readings. The warning describes those N readings, so it stands only
        # while it is true of them: a real Keras run flattened for five epochs
        # in the middle, then climbed again to its best at the last one, and
        # the banner still said it had stopped while the grade card beside it
        # said "still improving". Withdraw it when the window is no longer
        # flat, and let it fire again if the run flattens later.
        if primary_value is not None and len(self._primary) >= _PLATEAU_WINDOW:
            window = list(self._primary)[-_PLATEAU_WINDOW:]
            span = max(window) - min(window)
            ref = abs(window[0]) + 1e-9
            flat = span / ref < _PLATEAU_DELTA
            if flat and "plateau" not in self._fired:
                self._fired.add("plateau")
                warnings.append(
                    Warning(
                        kind="plateau",
                        epoch=epoch,
                        message=message(
                            self._plateau_message(direction_known), self.locale, counter
                        ),
                    )
                )
            elif not flat and "plateau" in self._fired:
                self._fired.discard("plateau")
                warnings.append(
                    Warning(
                        kind="plateau_cleared",
                        epoch=epoch,
                        message=message("warn_plateau_cleared", self.locale),
                    )
                )

        # LR drop
        if lr is not None:
            if self._lr_prev is not None and lr < self._lr_prev * _LR_DROP_RATIO:
                warnings.append(
                    Warning(
                        kind="lr_drop",
                        epoch=epoch,
                        message=message(
                            "warn_lr_drop",
                            self.locale,
                            old=f"{self._lr_prev:.2e}",
                            new=f"{lr:.2e}",
                        ),
                    )
                )
            self._lr_prev = lr

        return warnings
