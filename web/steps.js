// One step at a time. The links in <nav class="steps"> name the steps; data-in says on which steps a part of the page is shown.
// Without JavaScript everything is simply on one page. Old links such as #score still work.
(() => {
  const links = [...document.querySelectorAll(".steps a")], names = links.map(a => a.hash.slice(1)), parts = document.querySelectorAll("[data-in]");
  const main = document.querySelector("main"), pager = document.createElement("nav");
  pager.className = "pager"; pager.setAttribute("aria-label", "Back and next");
  main.append(pager);
  main.tabIndex = -1;

  function wanted() {
    const hash = decodeURIComponent(location.hash.slice(1));
    if (names.includes(hash)) return hash;
    const inside = hash && document.getElementById(hash)?.closest("[data-in]");
    return inside ? inside.dataset.in.split(" ")[0] : names[0];
  }
  function show(first) {
    const name = wanted(), at = names.indexOf(name);
    document.body.dataset.step = name;
    for (const p of parts) p.hidden = !p.dataset.in.split(" ").includes(name);
    links.forEach((a, i) => i === at ? a.setAttribute("aria-current", "step") : a.removeAttribute("aria-current"));
    const label = a => a.querySelector("span").textContent;
    pager.innerHTML = (at > 0 ? `<a href="#${names[at - 1]}">Back: ${label(links[at - 1])}</a>` : "") +
      (at < names.length - 1 ? `<a class="next" href="#${names[at + 1]}">Next: ${label(links[at + 1])}</a>` : `<a class="next" href="#${names[0]}">Start again</a>`);
    dispatchEvent(new Event("step"));
    if (first !== true || location.hash) scrollTo({ top: 0, behavior: "instant" });
    if (first !== true) main.focus({ preventScroll: true });
  }
  addEventListener("hashchange", show);
  show(true);
})();
