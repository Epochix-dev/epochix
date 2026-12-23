// Follow the light/dark choice made on the rest of the site. Material keeps it
// in localStorage under "<site root>.__palette"; with none, the system decides.
(function () {
  try {
    const root = new URL("..", location.href).pathname;
    const saved = JSON.parse(localStorage.getItem(root + ".__palette") || "null");
    const scheme = saved && saved.color && saved.color.scheme;
    if (scheme) document.documentElement.dataset.theme = scheme === "slate" ? "dark" : "light";
  } catch {
    // Storage blocked or unreadable: the system's setting stands.
  }
})();
