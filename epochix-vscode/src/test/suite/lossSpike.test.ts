/**
 * A jump in the loss short of a divergence, and the way back from it —
 * mirrors TestLossSpike in tests/unit/test_warning_detector.py. The two
 * recorded runs behind it are held word for word by storiesGolden.test.ts;
 * these are the edges no recording has.
 */
import * as assert from "assert";

import { StandaloneEngine } from "../../webview/StandaloneEngine";

const STEADY = [1.0, 0.8, 0.6, 0.5, 0.45, 0.4];

function warned(train: number[], val?: number[]): Array<[number | null, string, string]> {
  const engine = new StandaloneEngine();
  train.forEach((loss, i) => {
    const second = val === undefined ? "" : ` - val_loss: ${val[i].toFixed(4)}`;
    const accuracy = (0.5 + i * 0.02).toFixed(4);
    engine.feed(
      `Epoch ${i + 1}/${train.length} - loss: ${loss.toFixed(4)}${second} - val_accuracy: ${accuracy}\n`,
    );
  });
  engine.flush();
  return engine
    .warnings()
    .filter((w) => w.kind.startsWith("loss_spike") || w.kind.startsWith("divergence"))
    .map((w) => [w.epoch, w.kind, w.message]);
}
const fired = (train: number[], val?: number[]): Array<[number | null, string]> =>
  warned(train, val).map(([epoch, kind]) => [epoch, kind]);

suite("A jump in the loss", () => {
  test("is raised, and withdrawn when the loss is back", () => {
    assert.deepStrictEqual(fired([...STEADY, 1.5, 0.9, 0.8, 0.4]), [
      [7, "loss_spike"],
      [9, "loss_spike_cleared"],
    ]);
  });

  test("keeps its warning if the loss never comes back", () => {
    assert.deepStrictEqual(fired([...STEADY, 2.5, 2.4, 2.3, 2.2]), [[7, "loss_spike"]]);
  });

  test("is not one at the threshold, nor before five readings", () => {
    assert.deepStrictEqual(fired([...STEADY, 1.2]), []);
    assert.deepStrictEqual(fired([0.5, 0.4, 0.3, 0.2, 1.5, 0.2]), []);
  });

  test("is not said beside the divergence that already says it", () => {
    assert.deepStrictEqual(fired([...STEADY, 40]), [[7, "divergence"]]);
  });

  test("names the validation loss when only that jumped", () => {
    const got = warned([...STEADY, 0.38, 0.36], [...STEADY, 1.5, 0.5]);
    assert.deepStrictEqual(got.map(([, kind]) => kind), ["loss_spike", "loss_spike_cleared"]);
    assert.ok(got.every(([, , said]) => said.startsWith("Validation loss")), JSON.stringify(got));
  });

  test("is one warning when both losses jump", () => {
    const losses = [...STEADY, 1.5, 0.4];
    const got = warned(losses, losses);
    assert.deepStrictEqual(got.map(([, kind]) => kind), ["loss_spike", "loss_spike_cleared"]);
    assert.ok(got.every(([, , said]) => said.startsWith("Training loss")), JSON.stringify(got));
  });

  test("is not raised for a loss that always swings", () => {
    assert.deepStrictEqual(fired([0.1, 0.02, 0.09, 0.03, 0.1, 0.02, 0.18, 0.02, 0.2]), []);
  });
});
