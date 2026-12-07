// Before/after slider. Drag, tap or use the arrow keys; the switch picks the image on the right.
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".cmp");
  const stage = root.querySelector(".stage");
  const knob = root.querySelector(".knob");
  const after = root.querySelector(".after");
  const chips = root.querySelector(".chips");
  let pos = Number(root.dataset.pos || 50);

  const place = (p, glide = false) => {
    pos = Math.min(100, Math.max(0, p));
    root.dataset.pos = pos;
    root.classList.toggle("glide", glide);
    root.style.setProperty("--pos", `${pos}%`);
    knob.setAttribute("aria-valuenow", Math.round(pos));
  };
  const follow = (e, glide) => {
    const r = stage.getBoundingClientRect();
    place(((e.clientX - r.left) / r.width) * 100, glide);
  };
  const show = (i) => {
    after.src = data.layers[i].src;
    root.querySelector(".right").textContent = data.layers[i].label;
    root.dataset.layer = data.layers[i].label;  // kept when the tile changes
    chips.style.setProperty("--i", i);
    chips.querySelectorAll("button").forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
  };

  stage.style.aspectRatio = `${data.width} / ${data.height}`;
  root.querySelector(".before").src = data.before.src;
  root.querySelector(".left").textContent = data.before.label;
  chips.style.setProperty("--n", data.layers.length);
  chips.replaceChildren(...data.layers.map((layer, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = layer.label;
    b.onclick = () => show(i);
    return b;
  }));
  show(Math.max(0, data.layers.findIndex((layer) => layer.label === root.dataset.layer)));
  place(pos);

  stage.onpointerdown = (e) => {
    if (e.target.closest(".chips")) return;
    stage.setPointerCapture(e.pointerId);
    if (e.pointerType === "mouse") follow(e, true);
  };
  stage.onpointermove = (e) => stage.hasPointerCapture(e.pointerId) && follow(e, false);
  stage.onpointerup = (e) => stage.hasPointerCapture(e.pointerId) && e.pointerType !== "mouse" && follow(e, true);
  knob.onkeydown = (e) => {
    const step = { ArrowLeft: -5, ArrowRight: 5, Home: -100, End: 100 }[e.key];
    if (step) {
      e.preventDefault();
      place(pos + step, true);
    }
  };
}
