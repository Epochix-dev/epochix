"""Parser unit tests — one per framework fixture."""

from __future__ import annotations

from pathlib import Path

import pytest

from epochix.parsers.base import ParserContext
from epochix.parsers.huggingface import HFParser
from epochix.parsers.keras_tensorflow import KerasParser
from epochix.parsers.pytorch_lightning import PLParser
from epochix.parsers.registry import detect_parser
from epochix.parsers.ultralytics_yolo import YOLOParser
from epochix.parsers.universal import UniversalParser

DEMO = Path(__file__).parents[2] / "demo"


def _load_lines(name: str) -> list[str]:
    return (DEMO / name).read_text(encoding="utf-8").splitlines()


# ------------------------------------------------------------------ sniff


class TestPLParserSniff:
    def test_detects_pl_log(self) -> None:
        lines = _load_lines("pytorch_lightning.log")
        assert PLParser().sniff(lines[:50]) > 0.3

    def test_rejects_keras(self) -> None:
        lines = _load_lines("keras_image_classifier.log")
        assert PLParser().sniff(lines[:50]) < 0.3


class TestKerasParserSniff:
    def test_detects_keras_log(self) -> None:
        # Sampled as the pipeline samples it: real Keras output colours its
        # progress bar, and the summary table comes before the first epoch.
        from epochix.parsers.registry import SNIFF_SAMPLE_LINES
        from epochix.pipeline import _clean_line

        raw = (DEMO / "keras_image_classifier.log").read_bytes().decode("utf-8")
        lines = [c for c in (_clean_line(ln) for ln in raw.split("\n")) if c.strip()]
        assert KerasParser().sniff(lines[:SNIFF_SAMPLE_LINES]) > 0.5

    def test_rejects_hf(self) -> None:
        lines = _load_lines("huggingface_bert.log")
        assert KerasParser().sniff(lines[:50]) < 0.3


class TestHFParserSniff:
    def test_detects_hf_log(self) -> None:
        lines = _load_lines("huggingface_bert.log")
        assert HFParser().sniff(lines[:50]) > 0.5

    def test_rejects_pl(self) -> None:
        lines = _load_lines("pytorch_lightning.log")
        assert HFParser().sniff(lines[:50]) < 0.3


class TestYOLOParserSniff:
    def test_detects_yolo_log(self) -> None:
        # Sampled as the pipeline samples it: a real run's preamble — settings,
        # the layer table, the dataset scan — is longer than fifty lines, and
        # its rows carry progress-bar redraws until they are cleaned.
        from epochix.parsers.registry import SNIFF_SAMPLE_LINES
        from epochix.pipeline import _clean_line

        raw = (DEMO / "yolov8_detection.log").read_bytes().decode("utf-8")
        lines = [c for c in (_clean_line(ln) for ln in raw.split("\n")) if c.strip()]
        assert YOLOParser().sniff(lines[:SNIFF_SAMPLE_LINES]) > 0.3


# ------------------------------------------------------------------ parse


class TestPLParserParse:
    def test_extracts_loss_and_acc(self) -> None:
        line = "Epoch 5/30: 100%|████| 250/250 [00:13<00:00, loss=0.821, acc=0.612]"
        ctx = ParserContext(run_id="test", seq=1)
        metrics = PLParser().parse_line(line, ctx)
        keys = {m.key for m in metrics}
        assert "loss" in keys or "acc" in keys

    def test_epoch_tracked(self) -> None:
        line = "Epoch 5/30: 100%|████| 250/250 [00:13<00:00, loss=0.821, acc=0.612]"
        ctx = ParserContext(run_id="test", seq=1)
        PLParser().parse_line(line, ctx)
        assert ctx.current_epoch == 5.0
        assert ctx.total_epochs == 30

    def test_the_logged_training_loss_not_the_bars_running_loss(self) -> None:
        # Lightning 1.9's bar, as recorded (lightning_csvlogger_real.log): its
        # own running `loss=` beside the logged `train_loss=`. The CSVLogger
        # of that run wrote 0.5026952 for epoch 7's train_loss.
        line = (
            "Epoch 7: 100%|##########| 34/34 [00:00<00:00, 724.84it/s, loss=0.495,"
            " v_num=0, val_loss=0.478, val_acc=0.836, train_loss=0.503]"
        )
        ctx = ParserContext(run_id="test", seq=1)
        read = {m.key: m.value for m in PLParser().parse_line(line, ctx)}
        assert read == {"val_loss": 0.478, "val_acc": 0.836, "train_loss": 0.503}

    def test_the_running_loss_when_nothing_else_names_one(self) -> None:
        line = "Epoch 2: 100%|##########| 34/34 [00:00<00:00, 724.84it/s, loss=0.62, v_num=0]"
        ctx = ParserContext(run_id="test", seq=1)
        read = {m.key: m.value for m in PLParser().parse_line(line, ctx)}
        assert read == {"loss": 0.62}

    def test_a_hand_written_loop_keeps_both(self) -> None:
        # Not Lightning's bar: nothing says what a loop's `loss=` is.
        line = "Epoch 5/30: 100%|####| 250/250 [00:13<00:00, loss=0.821, train_loss=0.8]"
        ctx = ParserContext(run_id="test", seq=1)
        assert [m.key for m in PLParser().parse_line(line, ctx)] == ["loss", "train_loss"]

    @staticmethod
    def _told(lines: list[str]) -> list[list[tuple[str, float, float | None]]]:
        ctx = ParserContext(run_id="test")
        parser = PLParser()
        out = []
        for seq, line in enumerate(lines):
            ctx.seq = seq
            out.append([(m.key, m.value, m.epoch) for m in parser.parse_line(line, ctx)])
        return out

    _VALIDATION = "Validation DataLoader 0: 100%|##########| 2/2 [00:00<00:00, 995.68it/s]"

    @staticmethod
    def _bar(printed: int, readings: str) -> str:
        return f"Epoch {printed}: 100%|##########| 34/34 [00:00<00:00, 724.84it/s, {readings}]"

    def test_each_set_of_readings_once_an_epoch(self) -> None:
        # Lightning 1.9's drawings of two epochs' bars, as recorded
        # (lightning_csvlogger_real.log): done training, validation, the
        # bar after validation, the bar once train_loss is logged.
        told = self._told(
            [
                self._bar(0, "loss=0.652, v_num=0"),
                self._VALIDATION,
                self._bar(0, "loss=0.652, v_num=0, val_loss=0.560, val_acc=0.818"),
                self._bar(
                    0, "loss=0.652, v_num=0, val_loss=0.560, val_acc=0.818, train_loss=0.775"
                ),
                self._bar(
                    1, "loss=0.528, v_num=0, val_loss=0.560, val_acc=0.818, train_loss=0.775"
                ),
                self._VALIDATION,
                self._bar(
                    1, "loss=0.528, v_num=0, val_loss=0.500, val_acc=0.832, train_loss=0.775"
                ),
                self._bar(
                    1, "loss=0.528, v_num=0, val_loss=0.500, val_acc=0.832, train_loss=0.547"
                ),
            ]
        )
        assert told == [
            [("loss", 0.652, 0.0)],
            [],
            [("val_loss", 0.56, 1.0), ("val_acc", 0.818, 1.0)],
            [("train_loss", 0.775, 1.0)],
            [],  # the epoch before's results, all told
            [],
            # The epoch before's train_loss, still on the bar, is not this one's.
            [("val_loss", 0.5, 2.0), ("val_acc", 0.832, 2.0)],
            [("train_loss", 0.547, 2.0)],
        ]

    def test_a_validation_that_repeats_its_values_is_told(self) -> None:
        # Seq2seq demo, epochs 12 and 13: 1.050 and 0.822 both times. The
        # drawing after validation is the one before it, drawn again.
        same = "val_loss=1.050, val_acc=0.822, train_loss=0.203"
        told = self._told(
            [
                self._bar(13, same),
                self._VALIDATION,
                self._bar(13, same),
                self._bar(13, "val_loss=1.050, val_acc=0.822, train_loss=0.165"),
            ]
        )
        assert told == [
            [("val_loss", 1.05, 13.0), ("val_acc", 0.822, 13.0), ("train_loss", 0.203, 13.0)],
            [],
            [],
            [("val_loss", 1.05, 14.0), ("val_acc", 0.822, 14.0), ("train_loss", 0.165, 14.0)],
        ]

    def test_a_first_drawing_after_the_validation_bar_shows_the_epoch_before(self) -> None:
        # The last epoch of the recorded run: its bar reached 100% only once
        # validation had begun, still showing epoch 6's validation.
        told = self._told(
            [
                self._bar(6, "v_num=0, val_loss=0.472, val_acc=0.834, train_loss=0.504"),
                self._VALIDATION,
                self._bar(6, "v_num=0, val_loss=0.480, val_acc=0.838, train_loss=0.504"),
                self._bar(6, "v_num=0, val_loss=0.480, val_acc=0.838, train_loss=0.503"),
                "Epoch 7:  97%|#########7| 33/34 [00:00<00:00, 735.01it/s, v_num=0,"
                " val_loss=0.480, val_acc=0.838, train_loss=0.503]",
                self._VALIDATION,
                self._bar(7, "v_num=0, val_loss=0.480, val_acc=0.838, train_loss=0.503"),
                self._bar(7, "v_num=0, val_loss=0.478, val_acc=0.836, train_loss=0.503"),
            ]
        )
        assert told[2:] == [
            [("val_loss", 0.48, 7.0), ("val_acc", 0.838, 7.0)],
            [("train_loss", 0.503, 7.0)],
            [],  # epoch 7's bar, not finished
            [],  # validating epoch 7: its results are epoch 8's
            [],  # epoch 7, told already
            [("val_loss", 0.478, 8.0), ("val_acc", 0.836, 8.0)],
        ]

    def test_a_line_in_its_final_state_alone_tells_each_set_at_its_epoch(self) -> None:
        # The recording reduced to what a terminal shows: one drawing an
        # epoch, the one after validation, the epoch before's train_loss.
        told = self._told(
            [
                "Epoch 1:  97%|#########7| 33/34 [00:00<00:00, 735.01it/s, v_num=0,"
                " val_loss=0.560, val_acc=0.818, train_loss=0.775]",
                self._VALIDATION,
                self._bar(1, "v_num=0, val_loss=0.500, val_acc=0.832, train_loss=0.775"),
            ]
        )
        assert told[2] == [
            ("val_loss", 0.5, 2.0),
            ("val_acc", 0.832, 2.0),
            ("train_loss", 0.775, 1.0),
        ]

    def test_the_stop_notice_states_the_runs_length(self) -> None:
        ctx = ParserContext(run_id="test")
        line = "`Trainer.fit` stopped: `max_epochs=20` reached."
        assert PLParser().parse_line(line, ctx) == []
        assert ctx.total_epochs == 20

    def test_a_hidden_validation_bar_tells_validation_when_it_changes(self) -> None:
        told = self._told(
            [
                self._bar(0, "val_loss=0.900, train_loss=1.200"),
                self._bar(0, "val_loss=0.800, train_loss=1.200"),
                self._bar(0, "val_loss=0.800, train_loss=1.100"),
                self._bar(1, "val_loss=0.800, train_loss=1.100"),
            ]
        )
        assert told == [
            [("val_loss", 0.9, 0.0), ("train_loss", 1.2, 0.0)],
            [("val_loss", 0.8, 1.0)],
            [("train_loss", 1.1, 1.0)],
            [],
        ]

    def test_full_fixture_coverage(self) -> None:
        lines = _load_lines("pytorch_lightning.log")
        parser = PLParser()
        ctx = ParserContext(run_id="test")
        all_metrics = []
        for seq, line in enumerate(lines):
            ctx.seq = seq
            all_metrics.extend(parser.parse_line(line, ctx))
        keys = {m.key for m in all_metrics}
        assert "loss" in keys or "acc" in keys
        assert len(all_metrics) >= 30  # at least one metric per epoch


class TestKerasParserParse:
    def test_extracts_epoch(self) -> None:
        ctx = ParserContext(run_id="test", seq=1)
        KerasParser().parse_line("Epoch 5/20", ctx)
        assert ctx.current_epoch == 5.0

    def test_extracts_metrics(self) -> None:
        line = (
            "1563/1563 [==============================] - 8s - "
            "loss: 1.823 - accuracy: 0.324 - val_loss: 1.654 - val_accuracy: 0.381"
        )
        ctx = ParserContext(run_id="test", seq=1, current_epoch=1.0)
        metrics = KerasParser().parse_line(line, ctx)
        keys = {m.key for m in metrics}
        assert "loss" in keys
        assert "accuracy" in keys


class TestHFParserParse:
    def test_extracts_loss_and_epoch(self) -> None:
        line = "{'loss': 2.3456, 'learning_rate': 5e-05, 'epoch': 1.0}"
        ctx = ParserContext(run_id="test", seq=1)
        metrics = HFParser().parse_line(line, ctx)
        assert any(m.key == "loss" for m in metrics)
        assert ctx.current_epoch == 1.0

    def test_rejects_non_dict_line(self) -> None:
        ctx = ParserContext(run_id="test", seq=1)
        assert HFParser().parse_line("Training started.", ctx) == []


class TestUniversalParser:
    def test_kv_eq(self) -> None:
        line = "loss=0.432 accuracy=0.867"
        ctx = ParserContext(run_id="test", seq=1)
        metrics = UniversalParser().parse_line(line, ctx)
        keys = {m.key for m in metrics}
        assert "loss" in keys
        assert "accuracy" in keys

    def test_kv_colon(self) -> None:
        line = "train_loss: 0.234  val_loss: 0.312"
        ctx = ParserContext(run_id="test", seq=1)
        metrics = UniversalParser().parse_line(line, ctx)
        assert len(metrics) >= 1

    def test_epoch_header_on_metric_line(self) -> None:
        """`Epoch N/M: metrics` (epoch printed on the same line, no key=value
        form) must stamp the metrics with the epoch and set the total, so the
        dashboard shows the epoch number and a progress bar — not "Epoch —"."""
        ctx = ParserContext(run_id="test", seq=1)
        parser = UniversalParser()
        metrics = parser.parse_line("Epoch 1/8: train_loss=2.31 val_accuracy=0.24", ctx)
        assert ctx.current_epoch == 1.0
        assert ctx.total_epochs == 8
        assert all(m.epoch == 1.0 for m in metrics)
        # "Epoch" itself must not become a spurious metric
        assert not any(m.key.lower() == "epoch" for m in metrics)
        # a later line advances the epoch
        ctx.seq = 2
        m2 = parser.parse_line("Epoch 2/8: train_loss=1.6 val_accuracy=0.51", ctx)
        assert ctx.current_epoch == 2.0
        assert all(m.epoch == 2.0 for m in m2)

    def test_epoch_key_after_the_metrics_still_stamps_them(self) -> None:
        """`epoch=N` may come LAST on the line — the metrics before it still
        belong to epoch N.

        LiveReporter.log(**kwargs) serialises in call order, so a caller writing
        log(train_loss=..., epoch=e) — and the Lightning callback, which appends
        the epoch after collecting metrics — puts the epoch at the end. Stamping
        metrics as they were scanned attributed every one to the *previous*
        epoch and dropped epoch 0 entirely (it landed as epoch=None).
        """
        ctx = ParserContext(run_id="test", seq=1)
        parser = UniversalParser()

        metrics = parser.parse_line("val_loss=0.67 val_accuracy=0.79 epoch=0", ctx)
        assert ctx.current_epoch == 0.0
        assert metrics, "expected the metrics on the line"
        assert all(m.epoch == 0.0 for m in metrics), (
            f"metrics before the epoch key got a stale epoch: {[(m.key, m.epoch) for m in metrics]}"
        )

        ctx.seq = 2
        m2 = parser.parse_line("val_loss=0.58 val_accuracy=0.82 epoch=1", ctx)
        assert all(m.epoch == 1.0 for m in m2)
        # step keys are order-independent too
        ctx.seq = 3
        m3 = parser.parse_line("loss=0.4 step=120 epoch=2", ctx)
        assert all(m.epoch == 2.0 and m.step == 120 for m in m3)
        assert not any(m.key.lower() in {"epoch", "step"} for m in m3)

    def test_never_crashes_on_garbage(self) -> None:
        ctx = ParserContext(run_id="test", seq=1)
        garbage = [
            "!!!@@@###$$$",
            "\x00\x01\x02",
            "a" * 10_000,
            "",
            "loss=nan",
            "loss=inf",
        ]
        parser = UniversalParser()
        for bad_line in garbage:
            try:
                parser.parse_line(bad_line, ctx)
            except Exception as exc:  # noqa: BLE001
                pytest.fail(f"UniversalParser crashed on {bad_line!r}: {exc}")


# ------------------------------------------------------------------ registry


class TestDetectParser:
    def test_pl_wins_on_pl_log(self) -> None:
        lines = _load_lines("pytorch_lightning.log")
        parser = detect_parser(lines[:50])
        assert parser.name == "pytorch_lightning"

    def test_keras_wins_on_keras_log(self) -> None:
        lines = _load_lines("keras_image_classifier.log")
        parser = detect_parser(lines[:50])
        assert parser.name == "keras_tensorflow"

    def test_hf_wins_on_hf_log(self) -> None:
        lines = _load_lines("huggingface_bert.log")
        parser = detect_parser(lines[:50])
        assert parser.name == "huggingface"

    def test_fallback_on_unknown(self) -> None:
        parser = detect_parser(["hello world", "nothing here", "x=5"])
        assert parser.name == "universal"
