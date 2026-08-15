# Strange Portals

Dr. Strange Hand Portals — a live camera magic effect. OpenCV + MediaPipe hand tracking draws Endgame-accurate portals, shields, and spells in real time from your webcam.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## Features

- **Portals** — counter-rotating rings, a live warped and mirror-flipped view of your room inside every portal (the "other side"), golden sparks showering off the rim, embers drifting in the void
- **Rune band** — 24 angular glyphs orbiting the rim, rendered from real fonts
- **Honeycomb shield** — Strange's flood-wall hex lattice
- **Giant gateway portal** — huge portal straight out of the final battle
- **Red binding ropes** — wobbly ropes between two casting hands, like Strange roping Thanos
- **Two-hand orb** — a single portal that grows between your palms when hands come together
- **Energy trail, charging ball & shockwave** — gold magic-thread trail and fist-charge bursts

## Demo Gestures

| Gesture | Effect |
| --- | --- |
| index + another finger (2+ fingers) | Hold ~0.5s (or draw a circle) to cast a portal that follows your palm |
| fist | Charge a magic ring; open your hand to release a shockwave |
| 1 finger | Gold magic-thread trail |
| both hands close together | A single portal grows between the palms (stays until separated by ~2 hand widths) |
| both hands casting | A portal on each hand + red binding ropes |

## Requirements

- Python 3.9+
- A webcam

## Installation

```bash
git clone https://github.com/your-username/Strange_Portals.git
cd Strange_Portals
pip install -r requirements.txt
```

The MediaPipe hand-landmarker model (`hand_landmarker.task`) is downloaded automatically on first run. If download fails, grab it manually from:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

and place it next to `dr_strange_portals.py`.

## Usage

```bash
python dr_strange_portals.py
```

### Controls

| Key | Action |
| --- | --- |
| `q` / `ESC` | Quit |
| `p` | Force portal on first hand |
| `g` | Toggle the giant Endgame gateway portal |
| `c` | Clear all effects |
| `1` | Force "point" gesture |
| `2` | Force "cast" gesture |
| `3` | Force "shield" gesture |
| `4` | Force "fist" gesture |
| `0` | Disable forced gesture |

## Troubleshooting

- **Camera won't open** — make sure it's not in use by another application.
- **Errors during runtime** — details are appended to `portal_errors.log` next to the script.
- **Missing MediaPipe** — `pip install opencv-python mediapipe numpy Pillow matplotlib`.

## How It Works

`dr_strange_portals.py` tracks up to two hands with MediaPipe's `HandLandmarker`, classifies each hand into a gesture (`cast`, `fist`, `point`, `shield`, `idle`), and lets a `SpellCaster` decide a single active effect per frame. All magic is drawn on a transparent overlay and blended into the frame with a Gaussian glow, keeping the effect one-at-a-time, smooth, and stable.

## License

MIT
