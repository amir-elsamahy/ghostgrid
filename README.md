# GhostGrid

Fill the hidden parts of an aerial photo using an earlier photo of the same place, and see how far each filled pixel can be trusted.

**Try it:** https://ghostgrid.streamlit.app

Pick an example tile or upload two co-registered aerial images. The app hides part of the current image, or uses your mask, and shows:

* the fill;
* a per-pixel interval calibrated to contain the true value 90% of the time on average;
* the probability that the place changed since the earlier image;
* where each pixel's value came from;
* when the truth under the holes is known, the error and how often the truth falls inside the interval.

## Notebooks

* [GhostGrid](https://www.kaggle.com/code/amiresamelsamahy/ghostgrid): the main notebook, with the first model and its results
* [GhostGrid follow-up, part 1](https://www.kaggle.com/code/amiresamelsamahy/ghostgrid-followup-train): trains the two models the app uses
* [GhostGrid follow-up, part 2](https://www.kaggle.com/code/amiresamelsamahy/ghostgrid-followup): the blend rule, the calibrated intervals and the tests on WHU-CD and LEVIR-CD

## How it works

Two networks fill each hidden pixel. A U-Net sees only the current image; GhostGrid also sees the earlier one. A fixed rule, chosen on validation tiles, decides how much of each to use: the U-Net takes pixels next to visible ones and pixels the earlier image doesn't show, and elsewhere its weight is GhostGrid's change probability. The intervals come from conformal calibration on held-out tiles.

## Limits

The model was trained on one city (Christchurch, WHU-CD, 0.2 m per pixel) with synthetic holes. On LEVIR-CD it was no better than the U-Net that ignores the earlier image, and its fills are smooth averages, not a picture of what is really there. The 90% holds on average over tiles like the calibration ones, not for every pixel or every image.

## Files

| File | What it is |
|---|---|
| `streamlit_app.py` | The app: tile cards, a before/after slider, a panel with the scores and settings, and two tabs (trust maps, how the blend works) |
| `compare.js`, `compare.css` | The before/after slider, a small Streamlit component; works with a mouse, touch or the arrow keys |
| `style.css`, `.streamlit/config.toml` | The black theme and the phone layout |
| `ghostgrid_core.py` | Network definition, blending rule, intervals and provenance for one tile, as in the follow-up notebook |
| `deploy_config.json` | Blending rule and interval factors saved by the follow-up notebook |
| `weights/` | Half-precision weights of both networks, from part 1 of the follow-up |
| `examples/` | Four test tiles: three from the WHU-CD test area, one from the LEVIR-CD test split |

## Run it locally

```bash
pip install -r requirements.txt
```

```bash
streamlit run streamlit_app.py
```

It runs on a CPU, with Python 3.12. A new 512 px tile takes about 3 s; repeat views are cached. Streamlit is pinned to 1.67.0 because the styling depends on its page structure.

The app was checked in a CPU-only Kaggle notebook: on every example tile its scores match the follow-up notebook's to within 0.001 grey levels.

## Data

The example tiles come from [WHU-CD](https://gpcv.whu.edu.cn/data/building_dataset.html) and [LEVIR-CD](https://justchenhao.github.io/LEVIR/), which are shared for research use. Credit goes to their authors.
