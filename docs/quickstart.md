---
description: "Get a live Epochix dashboard for your training run: in VS Code with no Python, from a terminal with one pipe, or in a notebook."
hide:
  - toc
---

# Get started

See your training run told in plain English, with a grade and a live dashboard.
Pick where you train. Nothing to train yet?
[Try a recorded run in your browser](try/index.html).

## Tell your first run

=== "VS Code"

    <div class="ex-steps" markdown>

    1.  **Install the extension**

        Get it from the
        [Marketplace](https://marketplace.visualstudio.com/items?itemName=epochix.epochix),
        or run this command. Python isn't needed.

        ```bash title="Terminal"
        code --install-extension epochix.epochix
        ```

    2.  **Open a demo run**

        Click the **E** icon in the sidebar, then **▶ Try a Demo Run**. The
        dashboard opens on a recorded training run.

    3.  **Train as you always do**

        Run your script in the integrated terminal. The dashboard opens by
        itself as soon as Epochix recognises training output.

        ```bash title="Integrated terminal"
        python train.py
        ```

    </div>

    The Python package is optional here. Once it is installed, the extension
    uses it for run history, comparison and exports.

=== "Terminal"

    <div class="ex-steps" markdown>

    1.  **Install the package**

        Epochix runs on your own machine and needs no account.

        ```bash title="Terminal"
        pip install epochix
        ```

    2.  **Watch a run as it trains**

        Pipe your script's output into Epochix. Your browser opens on a
        dashboard that updates as the log prints.

        ```bash title="Terminal"
        python train.py 2>&1 | epochix --live
        ```

    3.  **Or read a finished log**

        Point it at a log you already have. With none at hand, `epochix demo`
        plays a recorded one.

        ```bash title="Terminal"
        epochix train.log
        ```

    </div>

    The [CLI reference](cli.md) has every command.

=== "Jupyter and Colab"

    <div class="ex-steps" markdown>

    1.  **Install the package**

        Run this once in the notebook.

        ```python title="Cell"
        %pip install epochix
        ```

    2.  **Read a finished log**

        The dashboard appears under the cell.

        ```python title="Cell"
        %load_ext epochix
        %epochix train.log
        ```

    3.  **Or follow a cell as it runs**

        Epochix runs the cell and tells its output as it prints.

        ```python title="Cell"
        %%epochix --live
        !python train.py
        ```

    </div>

    ??? note "How the notebook commands behave"

        The dashboard stays up for as long as the kernel runs. Both commands
        share it, on port 7860 unless `--port` says otherwise.

        A `%%epochix` cell runs as its own process: either Python, every line,
        or `!` shell commands, every line, with `{variables}` from the notebook
        expanded in them. It runs until the process ends, and interrupting the
        kernel stops it. The story is told from whatever was printed up to then.

## What you'll see

The dashboard on a real run, a small Keras network learning handwritten digits:
the grade, the sentence that explains it, and any warning with the numbers
behind it.

![The Epochix dashboard on the Keras demo run: a warning that progress has slowed, the network's layers, the grade and the story](_assets/dashboard-light.webp#only-light){ .ex-shot width="2040" height="1275" loading=lazy }
![The Epochix dashboard on the Keras demo run: a warning that progress has slowed, the network's layers, the grade and the story](_assets/dashboard-dark.webp#only-dark){ .ex-shot width="2040" height="1275" loading=lazy }

## Report from your code instead

Reading the log is enough for most runs. If you would rather not pipe it, add a
callback or call Epochix from your loop.

=== "PyTorch Lightning"

    ```bash title="Terminal"
    pip install "epochix[lightning]"
    ```

    ```python title="train.py"
    from epochix.integrations.lightning import StoryCallback
    import lightning as pl

    trainer = pl.Trainer(callbacks=[StoryCallback()])
    trainer.fit(model, datamodule=dm)
    ```

=== "Hugging Face Trainer"

    ```bash title="Terminal"
    pip install "epochix[hf]"
    ```

    ```python title="train.py"
    from epochix.integrations.hf import StoryCallback
    from transformers import Trainer, TrainingArguments

    trainer = Trainer(
        model=model,
        args=TrainingArguments(...),
        callbacks=[StoryCallback(primary_metric="eval_f1")],
    )
    trainer.train()
    ```

=== "Your own loop"

    ```bash title="Terminal"
    pip install epochix
    ```

    ```python title="train.py"
    from epochix.sdk import LiveReporter

    with LiveReporter(task="classification") as reporter:
        for epoch in range(50):
            # ... your training loop ...
            reporter.log(train_loss=loss.item(), val_accuracy=acc)
    ```

    `LiveReporter` can also show your
    [model's real layers and activity](training-loop.md#report-from-python-instead).

## If the dashboard looks empty

Ask Epochix what it could read. It names the metrics it found, the task it
inferred, and what to print to get the rest.

```bash title="Terminal"
epochix check train.log
```

??? example "What it prints for a log with only losses"

    ```text
      parser        universal
      task          custom
      epochs seen   5

      metrics found
        train_loss          5 values   0.4 -> 0.28
        val_loss            5 values   0.207 -> 0.187

      thresholds    built-in

      to improve this run
        ! No task-defining metric (accuracy / AUC / mAP50 / R2 / perplexity ...),
          so the run is told by val_loss and graded on how much it improved
          rather than on a fixed scale. Log one for a grade that says how
          good the model is, e.g.
            print(f"Epoch {epoch}/{total} train_loss={loss:.4f} val_accuracy={acc:.4f}")
        ! No model architecture - the Network panel will stay empty.
          Either print the model summary once at the start ...
    ```

## Where to go next

<div class="ex-cards" markdown>

-   [Your own training loop](training-loop.md)

    What to print, one line per epoch, for a full story and a grade.

-   [Supported frameworks](parsers.md)

    Every framework and metrics file Epochix reads.

-   [Coming from W&B or TensorBoard](existing-runs.md)

    Tell runs you already have, and keep your tracker.

-   [Configuration](config.md)

    Settings, your own grade thresholds, and a model for unusual logs.

-   [CLI reference](cli.md)

    Every command: export, compare, check and more.

-   [Deployment](deployment.md)

    Share one dashboard with your team, or put it behind a proxy.

</div>
