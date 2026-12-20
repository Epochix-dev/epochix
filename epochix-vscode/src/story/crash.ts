/**
 * Whether a log ends in an uncaught Python exception — a port of
 * src/epochix/story_engine/crash.py.
 *
 * Every run ended on "Training completed.", a crashed one too:
 * detectron2_gpu_real.log stops on Python's traceback for FloatingPointError,
 * interrupted.log on KeyboardInterrupt. The exception's name is the first line
 * under `Traceback (most recent call last):` that is not one of its frames,
 * and it is the error the run stopped on unless a reading comes after it
 * (Detectron2 logs a caught traceback before its last row).
 */

const TRACEBACK = "Traceback (most recent call last):";
// The exception's name, dotted when qualified, then a colon or nothing.
const RAISED = /^([A-Za-z_][\w.]{0,120})(?::|$)/;

export class CrashWatch {
  private _open = false;
  /** The exception the log's last traceback ended on, if nothing followed it. */
  error: string | null = null;

  /** One line of the log; `read` is whether any reading came from it. */
  feed(line: string, read: boolean): void {
    if (read) {
      this._open = false;
      this.error = null;
      return;
    }
    const text = line.trimEnd();
    if (text === TRACEBACK) {
      this._open = true;
      return;
    }
    if (!this._open || text === "" || text[0] === " " || text[0] === "\t") return;
    // The first line under a traceback that is not one of its frames.
    this._open = false;
    const raised = RAISED.exec(text);
    if (raised !== null) this.error = raised[1];
  }
}
