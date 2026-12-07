import base64
import io
import json
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
from PIL import Image, ImageFilter

import ghostgrid_core as gg

HERE = Path(__file__).parent
EXAMPLES = HERE / "examples"
MAIN = "https://www.kaggle.com/code/amiresamelsamahy/ghostgrid"
FOLLOW_UP = "https://www.kaggle.com/code/amiresamelsamahy/ghostgrid-followup"
HOLE = np.array([0.105, 0.12, 0.15])  # colour of hidden pixels in the input views
UPLOAD = "upload"

st.set_page_config(page_title="GhostGrid", page_icon=":material/grid_on:", layout="wide",
                   initial_sidebar_state="collapsed")
st.html(HERE / "style.css")

# Before/after slider, rendered on the page itself (no iframe), see compare.js
compare = st.components.v2.component(
    "ghostgrid_compare",
    html="<div class='cmp'><div class='stage'><img class='after' alt=''><img class='before' alt=''>"
         "<div class='bar'><div class='knob' role='slider' tabindex='0' aria-label='Divider between the two images' "
         "aria-valuemin='0' aria-valuemax='100'><svg viewBox='0 0 24 24' aria-hidden='true'>"
         "<path d='M9 7l-5 5 5 5M15 7l5 5-5 5'/></svg></div></div>"
         "<span class='tag left'></span><span class='tag right'></span>"
         "<div class='chips' role='group' aria-label='Image on the right'></div></div></div>",
    css=(HERE / "compare.css").read_text(), js=(HERE / "compare.js").read_text())


# Data and model, cached across reruns and sessions
@st.cache_resource(show_spinner=False)
def models():
    return gg.load_models()


@st.cache_data(show_spinner=False)
def examples():
    if not EXAMPLES.exists():
        return {}
    infos = {p.name: json.loads((p / "info.json").read_text()) if (p / "info.json").exists() else {}
             for p in EXAMPLES.iterdir() if p.is_dir()}
    return dict(sorted(infos.items(), key=lambda kv: (kv[1].get("order", 99), kv[0])))


def read_rgb(file, size=None):
    img = Image.open(file).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img).transpose(2, 0, 1)


def read_mask(file, size=None):
    img = Image.open(file).convert("L")
    if size is not None and img.size != size:
        img = img.resize(size, Image.NEAREST)
    return (np.asarray(img) > 127).astype(np.uint8)


@st.cache_data(show_spinner=False)
def load_example(name):
    folder = EXAMPLES / name
    return (read_rgb(folder / "current.png"), read_rgb(folder / "earlier.png"),
            read_mask(folder / "mask.png"), read_mask(folder / "earlier_mask.png"))


@st.cache_data(show_spinner=False)
def random_holes(seed, h, w):
    rng = np.random.default_rng(seed)
    return gg.occlusion(h, w, rng), gg.occlusion(h, w, rng)


def crop(a, h, w):
    """Centre crop of the last two axes."""
    y, x = (a.shape[-2] - h) // 2, (a.shape[-1] - w) // 2
    return a[..., y:y + h, x:x + w]


# Rendering
def hwc(x):
    x = np.asarray(x)
    x = x.astype(np.float32) / 255 if x.dtype == np.uint8 else x
    return np.clip(x.transpose(1, 2, 0), 0, 1)


def webp(img, quality=80, size=None, blur=0):
    pil = Image.fromarray(np.round(img * 255).astype(np.uint8))
    if size:
        pil.thumbnail((size, size), Image.LANCZOS)
    if blur:
        pil = pil.filter(ImageFilter.GaussianBlur(blur))
    buf = io.BytesIO()
    pil.save(buf, "WEBP", quality=quality, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def with_holes(img, mask):
    img = hwc(img).copy()
    img[mask > 0] = HOLE
    return img


def colormap(x, name, vmax):
    return matplotlib.colormaps[name](np.clip(x / vmax, 0, 1))[..., :3]


def scale(name, low, high):
    stops = ", ".join(f"rgb{tuple(int(255 * c) for c in matplotlib.colormaps[name](t)[:3])}"
                      for t in np.linspace(0, 1, 6))
    return f"<div class='gg-scale'>{low}<i style='background:linear-gradient(90deg, {stops})'></i>{high}</div>"


def figure(img, title, note="", extra=""):
    note = f"<span>{note}</span>" if note else ""
    return (f"<figure class='gg-fig'><img src='{webp(img, size=384)}' alt='{title}' decoding='async'>"
            f"<figcaption>{title}{note}{extra}</figcaption></figure>")


def grid(figures):
    return f"<div class='gg-grid gg-{len(figures)}'>{''.join(figures)}</div>"


def stat(label, value, note="", main=False):
    return (f"<div class='gg-stat{' gg-main' if main else ''}'><span>{label}</span><b>{value}</b>"
            f"<small>{note}</small></div>")


def dimmed(img, factor):
    return hwc(img).mean(2, keepdims=True).repeat(3, 2) * factor


def in_holes(colours, mask, img):
    """Colour map inside the holes, the dimmed image around them."""
    return np.where(mask[..., None] > 0, colours, dimmed(img, 0.3))


def provenance_view(fill, cls):
    return np.where(cls[..., None] == 0, dimmed(fill, 0.8), 0.45 * hwc(fill) + 0.55 * gg.PROV_COLORS[cls])


LEGEND = "<div class='gg-legend'>" + "".join(
    f"<span><i style='background:rgb{tuple(int(255 * v) for v in (c if i else (0.5, 0.5, 0.5)))}'></i>{name}</span>"
    for i, (c, name) in enumerate(zip(gg.PROV_COLORS, gg.PROV_NAMES))) + "</div>"


@st.cache_data(show_spinner=False)
def gallery_css(names):
    """Each example card shows its tile as the background."""
    rules = []
    for i, name in enumerate(names):
        img = np.asarray(Image.open(EXAMPLES / name / "current.png").convert("RGB")) / 255
        rules.append(f".st-key-tile{i} button {{ background-image: url('{webp(img, 60, 192)}'); }}")
    return "<style>" + "\n".join(rules) + "</style>"


@st.cache_data(show_spinner=False, max_entries=16)
def view(current, mask, earlier, earlier_mask, truth_known):
    """Run the model on one tile and render everything the page shows."""
    out = gg.reconstruct(models(), current, mask, earlier, earlier_mask)
    hid = mask > 0
    truth = current.astype(np.float32) / 255
    rule = models()["config"]["blend_rule"]

    layers = [("Fill", hwc(out["fill"]))] + ([("Actual", hwc(current))] if truth_known else []) + [
        ("Earlier", with_holes(earlier, earlier_mask))]
    stage = dict(width=int(mask.shape[1]), height=int(mask.shape[0]),
                 before=dict(label=f"{hid.mean():.0%} hidden", src=webp(with_holes(current, mask))),
                 layers=[dict(label=label, src=webp(img)) for label, img in layers])

    trust = []
    if truth_known:
        err = np.abs(out["fill"] - truth).mean(0) * 255
        trust.append(figure(in_holes(colormap(err, "magma", 60), mask, out["fill"]), "Error",
                            extra=scale("magma", "0", "60")))
    trust += [figure(in_holes(colormap(out["half_width"] * 255, "viridis", 60), mask, out["fill"]), "Uncertainty",
                     "90% interval", scale("viridis", "±0", "±60")),
              figure(colormap(out["p_change"], "RdYlBu_r", 1), "Change since earlier image",
                     extra=scale("RdYlBu_r", "0", "1")),
              figure(provenance_view(out["fill"], out["provenance"]), "Source of each pixel")]
    inside = [figure(hwc(out["unet"]), "U-Net", "current image only"),
              figure(hwc(out["ghostgrid"]), "GhostGrid", "both images"),
              figure(in_holes(colormap(out["weight_unet"], "cividis", 1), mask, out["fill"]), "Blend weight",
                     extra=scale("cividis", "GhostGrid", "U-Net"))]

    if truth_known:
        mae = {k: np.abs(out[k] - truth).mean(0)[hid].mean() * 255 for k in ("fill", "ghostgrid", "unet")}
        covered = (np.abs(out["fill"] - truth).max(0) <= out["half_width"])[hid].mean()
        stats = [stat("Error on hidden pixels", f"{mae['fill']:.1f}", "Mean, in grey levels from 0 to 255. Lower is better.",
                      main=True),
                 stat("GhostGrid alone", f"{mae['ghostgrid']:.1f}", "uses both images"),
                 stat("U-Net alone", f"{mae['unet']:.1f}", "ignores the earlier image"),
                 stat("Truth inside interval", f"{covered:.0%}", "target 90% on average")]
    else:
        stats = [stat("Hidden", f"{hid.mean():.0%}", "of the image", main=True),
                 stat("Interval", f"±{out['half_width'][hid].mean() * 255:.0f}", "grey levels, mean"),
                 stat("Likely changed", f"{(out['p_change'][hid] >= 0.5).mean():.0%}", "of hidden pixels"),
                 stat("Filled by the U-Net", f"{out['weight_unet'][hid].mean():.0%}", "of hidden pixels")]

    how = (f"Two networks fill each hidden pixel. The U-Net sees only the current image; GhostGrid also sees the "
           f"earlier one. The U-Net takes every pixel within {rule['edge']} px of a visible pixel and every pixel "
           "the earlier image does not show; elsewhere its weight is GhostGrid's change probability. The rule was "
           "chosen on validation tiles. Intervals come from conformal calibration on held-out tiles, so the 90% "
           "holds on average over tiles like those, not for every pixel or every image.")
    # A tiny blurred copy of the fill tints the side panel, like frosted glass over the photo
    return dict(stage=stage, glow=webp(hwc(out["fill"]), 70, size=48, blur=4), trust=grid(trust) + LEGEND,
                inside=grid(inside) + f"<p class='gg-note'>{how}</p>",
                stats=f"<div class='gg-stats'>{''.join(stats)}</div>")


# Page
st.markdown(
    "<nav class='gg-nav'><div><b>GhostGrid</b><span>"
    f"<a href='{MAIN}' target='_blank'>Notebook</a><a href='{FOLLOW_UP}' target='_blank'>Follow-up</a>"
    "</span></div></nav>"
    "<div class='gg-hero'><div class='gg-title' role='heading' aria-level='1'>Fill the hidden parts of an aerial photo."
    "</div><p>GhostGrid uses an earlier photo of the same place and shows how far each filled pixel can be trusted."
    "</p></div>", unsafe_allow_html=True)

names = examples()
if "pick" not in st.session_state:
    st.session_state.pick = next(iter(names), UPLOAD)
pick = st.session_state.pick


def choose(name):
    st.session_state.pick = name


st.html(gallery_css(tuple(names)))
with st.container(key="gallery", horizontal=True, gap="small"):
    for i, (name, info) in enumerate(names.items()):
        st.button(info.get("short", info.get("title", name).split(" (")[0]), key=f"tile{i}", on_click=choose,
                  args=(name,), type="primary" if pick == name else "secondary")
    st.button("Upload", key="tile_upload", icon=":material/add:", on_click=choose, args=(UPLOAD,),
              type="primary" if pick == UPLOAD else "secondary")

uploads = st.container(key="uploads") if pick == UPLOAD else None
stage_col, side = st.columns([1.35, 1], gap="medium")

with side, st.container(key="inspector"):
    stats_slot = st.empty()
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        if pick == UPLOAD:
            holes = st.segmented_control("Holes", ["Random", "My mask"], default="Random", required=True,
                                         key="holes_upload")
        else:
            holes = st.segmented_control("Holes", ["Test set", "Random"], default="Test set", required=True,
                                         key="holes_example")
        if holes == "Random":
            st.session_state.setdefault("seed", 0)
            st.button("New holes", key="shuffle", icon=":material/shuffle:",
                      on_click=lambda: st.session_state.update(seed=st.session_state.seed + 1))
    truth_known = True
    if holes == "Test set":
        hide_earlier = st.toggle("Earlier image partly hidden", value=True, key="hide_earlier_test")
    elif holes == "Random":
        hide_earlier = st.toggle("Earlier image partly hidden", value=False, key="hide_earlier_random")
    else:
        hide_earlier = False
        truth_known = st.toggle("Image is complete under the mask", value=False, key="truth",
                                help="Turn on if you drew the mask over a complete image, so the fill can be scored.")
    if pick == UPLOAD:
        caption = ("Two co-registered RGB images of the same place, ideally about 0.2 m per pixel. "
                   "Larger images are cropped to the central 512 px.")
    else:
        caption = names[pick].get("description", "")
    st.markdown(f"<p class='gg-caption'>{caption}</p>", unsafe_allow_html=True)

if pick == UPLOAD:
    with uploads:
        kinds = ["png", "jpg", "jpeg", "tif", "tiff"]
        files = st.columns(3 if holes == "My mask" else 2)
        up_current = files[0].file_uploader("Current image", type=kinds)
        up_earlier = files[1].file_uploader("Earlier image", type=kinds)
        up_mask = files[2].file_uploader("Mask, white = hidden", type=kinds[:3]) if holes == "My mask" else None
    if up_current is None or up_earlier is None or (holes == "My mask" and up_mask is None):
        stage_col.markdown("<div class='gg-empty'>Add a current and an earlier image of the same place"
                           f"{' and a mask' if holes == 'My mask' else ''} to start.</div>", unsafe_allow_html=True)
        st.stop()
    current = read_rgb(up_current)
    full_size = (current.shape[2], current.shape[1])
    earlier = read_rgb(up_earlier, full_size)
    h, w = (min(512, s) // 32 * 32 for s in current.shape[1:])
    if h < 64 or w < 64:
        stage_col.error("The images need to be at least 64 x 64 px.")
        st.stop()
    current, earlier = crop(current, h, w), crop(earlier, h, w)
    if holes == "My mask":
        test_mask = crop(read_mask(up_mask, full_size), h, w)
else:
    current, earlier, test_mask, test_earlier_mask = load_example(pick)

h, w = current.shape[1:]
if holes == "Random":
    mask, earlier_mask = random_holes(st.session_state.seed, h, w)
else:
    mask, earlier_mask = test_mask, test_earlier_mask if holes == "Test set" else np.zeros_like(test_mask)
if not hide_earlier:
    earlier_mask = np.zeros_like(mask)
if not mask.any():
    stage_col.warning("The mask hides nothing.")
    st.stop()

with stage_col, st.container(key="viewer"):
    with st.spinner("Reconstructing"):
        page = view(current, mask, earlier, earlier_mask, truth_known)
    compare(data=page["stage"], key="stage")
st.html(f"<style>.st-key-inspector {{ --gg-glow: url('{page['glow']}'); }}</style>")
stats_slot.markdown(page["stats"], unsafe_allow_html=True)

trust_tab, how_tab = st.tabs(["Trust", "How it works"])
trust_tab.markdown(page["trust"], unsafe_allow_html=True)
how_tab.markdown(page["inside"], unsafe_allow_html=True)

st.markdown(
    "<div class='gg-foot'>Trained on 0.2 m aerial photos of Christchurch (WHU-CD) with synthetic holes. On other "
    "imagery it was no better than the U-Net that ignores the earlier image, and its fills are smooth averages, "
    "not a picture of what is really hidden. "
    f"<a href='{FOLLOW_UP}' target='_blank'>Results and limits</a></div>", unsafe_allow_html=True)
