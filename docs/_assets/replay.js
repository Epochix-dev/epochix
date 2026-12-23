/*
 * The landing page's replay (overrides/home.html). The steps are Epochix's own
 * telling of a recorded run, worked out while the site was built by
 * scripts/docs_hooks.py; this only moves between them.
 */
(function () {
  const STEP_MS = 700;
  let stop = () => {};

  function mount(root) {
    const steps = JSON.parse(root.dataset.steps);
    const log = root.querySelector("[data-log]");
    const lines = [...log.querySelectorAll("li")];
    const play = root.querySelector("[data-play]");
    const range = root.querySelector("input[type=range]");
    const grade = root.querySelector("[data-grade]");
    const line = root.querySelector("[data-line]");
    const dot = root.querySelector("[data-dot]");
    const outs = [...root.querySelectorAll("[data-out]")];
    let at = steps.length - 1;
    let timer = null;

    // Keep the newest printed line in view.
    function follow() {
      log.scrollTop = log.scrollHeight;
    }

    function show(i) {
      at = i;
      const step = steps[i];
      for (const out of outs) out.textContent = step[out.dataset.out];
      grade.dataset.grade = step.grade;
      line.setAttribute("points", steps.slice(0, i + 1).map((s) => `${s.x},${s.y}`).join(" "));
      dot.setAttribute("cx", step.x);
      dot.setAttribute("cy", step.y);
      lines.forEach((li, n) => {
        li.hidden = n > i;
        li.classList.toggle("is-now", n === i);
      });
      follow();
      range.value = String(step.epoch);
      range.setAttribute("aria-valuetext", `Epoch ${step.epoch}: grade ${step.grade}, ${step.value}`);
    }

    // Hold room for the longest sentence at this width, so the page below
    // does not move while the run plays.
    function fit() {
      for (const name of ["story", "note"]) {
        const out = root.querySelector(`[data-out=${name}]`);
        out.style.minHeight = "0";
        let tallest = 0;
        for (const step of steps) {
          out.textContent = step[name];
          tallest = Math.max(tallest, out.offsetHeight);
        }
        out.style.minHeight = `${tallest}px`;
        out.textContent = steps[at][name];
      }
      // New widths or fonts change the log's height too.
      follow();
    }

    function pause() {
      clearInterval(timer);
      timer = null;
      play.textContent = at === steps.length - 1 ? "Play again" : "Play";
    }

    function start() {
      if (at === steps.length - 1) show(0);
      play.textContent = "Pause";
      timer = setInterval(() => {
        show(at + 1);
        if (at === steps.length - 1) pause();
      }, STEP_MS);
    }

    play.addEventListener("click", () => (timer ? pause() : start()));
    range.addEventListener("input", () => {
      const to = Number(range.value) - 1;
      if (timer) pause();
      show(to);
      pause();
    });
    root.querySelector("[data-controls]").hidden = false;
    fit();
    addEventListener("resize", fit);
    document.fonts.ready.then(fit);

    // Someone who asked for less motion gets the finished run and the slider.
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      show(at);
      pause();
    } else {
      start();
    }
    return () => {
      clearInterval(timer);
      removeEventListener("resize", fit);
    };
  }

  function init() {
    stop();
    stop = () => {};
    const root = document.querySelector("[data-replay]");
    if (root) stop = mount(root);
  }

  // Material swaps the page's content on navigation and announces it here.
  if (typeof document$ !== "undefined") document$.subscribe(init);
  else init();
})();
