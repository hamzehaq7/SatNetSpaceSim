# SatNet SpaceSim
This repository is linked to our conference paper titled "SatNet SpaceSim: A Platform for Performance Analysis of Small Satellites Mega-Constellations"

Paper link: [to be added]

## What's inside
* **`linkbudget.py`** — the shared core. Single source of truth for all link-budget physics (dB conversions, slant range, free-space loss, SNR, and BER for M-PSK / M-QAM). Both the web app and the paper figures import from here.
* **`app.py`** + **`templates/`** + **`static/`** — an interactive **web UI** (Flask) for link budget analysis. Replaces the old `ipywidgets` notebook GUI.
* **`paper_graphs.py`** — code used to plot the figures found in the paper.

## Setup
```bash
pip install -r requirements.txt
```

## Run the web app
```bash
python app.py
```
Then open http://localhost:5000 in your browser. Enter your parameters (geometry, RF link, losses, modulation) and the app shows the slant range, free-space / total loss, SNR, BER, an interactive 3D satellite position, and an SNR-vs-elevation chart.

## Citation

If you find this project helpful or use it in your research, please consider citing it:

```
@inproceedings{SatNet SpaceSim: A Platform for Performance Analysis of Small Satellites Mega-Constellations,
  author = {Hamzeh Abu Qamar, Khaled Mohammed, Ruhul Amin Khalil, and Nasir Saeed},
  year = {2024},
  link = {https://github.com/hamzehaq7/SatNetSpaceSim}
}
```

## Acknowledgments
This work is supported by IEEE Antennas and Propagation Society Undergraduate Summer Research Scholarship
