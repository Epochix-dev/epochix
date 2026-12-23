// Follow the light/dark choice made on the rest of the site, and change it from
// here. Material keeps it in localStorage under "<site root>.__palette"; with
// none, the system decides.
(function () {
  const root = document.documentElement;
  const key = new URL("..", location.href).pathname + ".__palette";
  const system = matchMedia("(prefers-color-scheme: dark)");

  try {
    const saved = JSON.parse(localStorage.getItem(key) || "null");
    const scheme = saved && saved.color && saved.color.scheme;
    if (scheme) root.dataset.theme = scheme === "slate" ? "dark" : "light";
  } catch {
    // Storage blocked or unreadable: the system's setting stands.
  }

  // Written as Material writes it: which of mkdocs.yml's palettes, and its values.
  function save(dark) {
    const color = {
      media: `(prefers-color-scheme: ${dark ? "dark" : "light"})`,
      scheme: dark ? "slate" : "default",
      primary: "custom",
      accent: "custom",
    };
    try {
      localStorage.setItem(key, JSON.stringify({ index: dark ? 1 : 0, color }));
    } catch {
      // Storage blocked: the choice lasts for this page.
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const button = document.getElementById("theme");
    const isDark = () => (root.dataset.theme ? root.dataset.theme === "dark" : system.matches);
    function label() {
      button.classList.toggle("is-dark", isDark());
      button.title = isDark() ? "Switch to light mode" : "Switch to dark mode";
      button.setAttribute("aria-label", button.title);
    }
    button.addEventListener("click", () => {
      const dark = !isDark();
      root.dataset.theme = dark ? "dark" : "light";
      save(dark);
      label();
    });
    system.addEventListener("change", label);
    button.hidden = false;
    label();
    // On a phone the tabs scroll sideways, and this page's own is the last.
    const tabs = document.querySelector(".tabs");
    const toEnd = () => (tabs.scrollLeft = tabs.scrollWidth);
    toEnd();
    // The site's font is wider than the one shown until it loads.
    document.fonts.ready.then(toEnd);
  });
})();
