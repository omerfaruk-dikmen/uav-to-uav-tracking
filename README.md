# uav-2-uav-detection

Real-time UAV-to-UAV **detection, multi-tracker target tracking, lock-on logic, guidance, and ArduPlane SITL integration** split into two decoupled processes communicating over ZeroMQ TCP.

Built around a **YOLO26s** detector (filtered to COCO class `4` / `airplane`), a modular tracker evaluation suite (`KCF`, `CSRT`, `Lucas–Kanade`, `ByteTrack`), deterministic lock-on state management, and reproducible offline benchmarks.

## Demo

![UAV-to-UAV Detection & Tracking Demo](docs/assets/demo.gif)

*[Watch full-quality MP4 (720p, 30 fps)](docs/assets/demo.mp4)*

---

## System Architecture

```mermaid
flowchart LR
    subgraph Aircraft["Aircraft Software (uav_detection.sender)"]
        SRC["Video / Frame Source"] --> DET["YOLO26s Detector (airplane, class 4)"]
        DET --> TRK["Tracker (KCF / CSRT / LK / ByteTrack)"]
        TRK --> SEL["Target Selector & Gate"]
        SEL --> ENC["JPEG + JSON Metadata"]
    end

    ENC -- "ZeroMQ TCP :5000" --> RX["Frame Receiver"]

    subgraph GCS["Ground Control Station (uav_detection.ground_station)"]
        RX --> LOCK["LockJudge (4 s lock, 200 ms tol.)"]
        LOCK --> GUIDE["GuidanceMaker (hysteresis, 10 Hz)"]
        RX --> UI["Live View / Lock Log CSV"]
    end

    GUIDE -- "ZeroMQ TCP :5002" --> SEL
    SEL -. "optional --sitl (pymavlink)" .-> SITL["ArduPlane SITL (:5763)"]
```

### Aircraft Software (`src/uav_detection/sender.py`)
Runs the onboard perception and control pipeline on every frame:
- **Detection:** Runs `YOLO26s` (`classes=[4]`) to detect only `airplane` targets (`detector.py`).
- **Tracking & Target Selection:** Updates the active tracker on full-resolution frames and applies spatial/size matching gates, confirmation frames, and a bounded unconfirmed-tracker timeout (`tracker_onay_ms = 1000 ms`) to suppress drift (`tracking.py`, `target.py`).
- **Streaming:** Resizes the frame (default `960 px` width), overlays either `sade` (hit area + final target) or `debug` (adds raw YOLO and tracker boxes), and publishes JPEG + JSON frames over ZeroMQ TCP (`transport.py`).
- **Non-blocking Guidance & SITL:** Reads ground steering commands every frame. With `--sitl`, connects to ArduPlane SITL via `pymavlink`, climbs to a safe altitude in `GUIDED` mode, converts steering offsets to rate-limited `SET_ATTITUDE_TARGET` commands with altitude guardrails, and triggers an `AUTO` landing mission on exit (`flight.py`, `command.py`).

### Ground Control Station (`src/uav_detection/ground_station.py`)
Decoupled receiver responsible for visualization, lock decisions, and steering commands:
- **Lock-on State Machine (`lock.py`):** Evaluates whether the target center stays inside the hit area (horizontal `25%`, vertical `10%` margins) and meets minimum target size (`≥ 5%` of frame). Uses **source timestamps (`zaman_ms`)** so lock timing is independent of processing FPS: `4000 ms` continuous lock, `200 ms` cumulative gap tolerance, cooldown after completion, and CSV logging.
- **Guidance Generation (`steering.py`):** Computes normalized center error `(ex, ey) ∈ [-1, +1]` with hysteresis deadzone (`0.05` / `0.08`) to prevent command jitter at boundaries, rate-limited to `10 Hz` over ZeroMQ.
- **Headless Mode:** Supports `--headless` for automated benchmarking and server runs.

---

## Tracker Benchmark Results

Evaluated across **7 videos × 15/30 FPS (14 sessions)**. Every tracker processes the exact same frames and detections within each session; gap closure measures how accurately a tracker bridges frames where the detector drops the target, verified against the detector's return box within the matching gate.

> *Note: Chart labels are currently in Turkish (generated directly by `scripts/tracker_analiz.py`).*

### Speed vs. Verified Gap Closure

![Speed vs Verified Gap Closure](docs/assets/denge.png)

### Break Reduction & Continuous Tracking

![Break Reduction and Continuous Tracking](docs/assets/kopma_kesintisiz.png)

### Summary Tables

#### 30 FPS (`433` gaps / `112.4 s` total gap duration)

| Tracker | Verified Gap Closure % | Full Bridge % | Drift % | Breaks (Total / per min) | Break Reduction % | Continuous Track (s) | Longest Track (s) | Proc. FPS | Tracker ms (med / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO only | — | — | — | 235 / 25.75 | — | 14.3 (×1.00) | 34.2 | **41.3** | — |
| KCF | 36.2 | 67.2 | 15.2 | 67 / 7.34 | 71.5 | **22.1 (×1.54)** | **60.7** | 28.1 | 6.9 / 19.8 |
| CSRT | **49.6** | **77.4** | 17.1 | **43 / 4.71** | **81.7** | 21.1 (×1.47) | 45.0 | 11.2 | 50.6 / 101.3 |
| Lucas–Kanade | 46.1 | 69.3 | 13.4 | 56 / 6.14 | 76.2 | 19.9 (×1.39) | 45.1 | 26.1 | 13.5 / 21.1 |
| ByteTrack | 9.9 | 30.9 | **7.0** | 82 / 8.98 | 65.1 | 15.3 (×1.07) | 34.0 | 39.1 | **0.7 / 1.1** |

#### 15 FPS (`275` gaps / `111.9 s` total gap duration)

| Tracker | Verified Gap Closure % | Full Bridge % | Drift % | Breaks (Total / per min) | Break Reduction % | Continuous Track (s) | Longest Track (s) | Proc. FPS | Tracker ms (med / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO only | — | — | — | 187 / 20.48 | — | 13.5 (×1.00) | 33.8 | 29.6 | — |
| KCF | **32.0** | **59.3** | 15.3 | 63 / 6.90 | 66.3 | **21.4 (×1.59)** | **55.6** | 24.0 | 6.4 / 16.8 |
| CSRT | 31.9 | **59.3** | 20.5 | **39 / 4.27** | **79.1** | 21.3 (×1.58) | 42.3 | 11.7 | 47.8 / 93.3 |
| Lucas–Kanade | 28.9 | 49.5 | 17.1 | 61 / 6.68 | 67.4 | 19.5 (×1.45) | 41.2 | 22.3 | 13.4 / 22.1 |
| ByteTrack | 5.4 | 17.5 | **9.2** | 103 / 11.28 | 44.9 | 9.6 (×0.72) | 18.8 | **30.2** | **0.7 / 1.1** |

### Key Takeaways
- **Highest bridging accuracy (`CSRT`):** Closes **49.6%** of detector gaps at 30 FPS and cuts tracking breaks by **81.7%**, but at **50.6 ms** median update cost (`11.2 FPS`), making it unsuitable for strict 30 FPS onboard budgets without acceleration.
- **Best real-time trade-off (`KCF` & `Lucas–Kanade`):** `KCF` delivers the longest continuous tracking (**22.1 s**, **60.7 s** max) at **28.1 FPS** (`6.9 ms` median), while `Lucas–Kanade` achieves **46.1%** gap closure with lower drift (`13.4%`) at **26.1 FPS** (`13.5 ms` median).
- **Lowest latency & drift (`ByteTrack`):** Runs in **0.7 ms** median (**39.1 FPS**) with only **7.0%** drift. Its low gap closure is intentional: Kalman coasting predictions (`tahmin: true`) are not emitted as confirmed target boxes.

---

## Project Structure

```text
uav-2-uav-detection/
├── config/
│   └── default.toml       # Model (YOLO26s), tracker, lock, network, and SITL config
├── docs/
│   └── assets/            # Tracker benchmark charts
├── scripts/               # Comparison, recording analysis, and SITL launcher scripts
├── src/
│   └── uav_detection/     # Core package (detector, tracking, target, lock, steering, flight, ...)
├── tests/                 # Unit and smoke tests (118 tests)
├── pyproject.toml
└── requirements.txt
```

> `models/`, `videolar/`, and `outputs/` are excluded via `.gitignore`.

---

## Quick Start

Requires Python `>= 3.11`.

```powershell
git clone https://github.com/<USERNAME>/uav-2-uav-detection.git
cd uav-2-uav-detection

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Download the YOLO26s Model

Because `models/` and `*.pt` are gitignored, place `yolo26s.pt` in `models/` once before running (the detector intentionally disables implicit auto-download on missing paths):

```powershell
python -c "from ultralytics import YOLO; import shutil, os; os.makedirs('models', exist_ok=True); YOLO('yolo26s.pt'); shutil.move('yolo26s.pt', 'models/yolo26s.pt')"
```

### Run (Two Terminals)

**Terminal 1 — Ground Control Station:**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uav_detection.ground_station
```

**Terminal 2 — Aircraft Software:**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uav_detection.sender --source path\to\video.mp4 --tracker bytetrack --gorunum debug
```

#### Useful CLI Options

```powershell
# Supported trackers: none, kcf, csrt, lucas_kanade, bytetrack
# Supported views:    sade, debug

# Limit processing FPS and record video + per-frame JSONL
python -m uav_detection.sender --source path\to\video.mp4 --tracker kcf --fps 30 --kaydet

# Run all 5 modes on the same video and generate comparison tables/charts
python -m uav_detection.sender --source path\to\video.mp4 --compare

# Headless ground station (no GUI window)
python -m uav_detection.ground_station --headless

# ArduPlane SITL mode (3 terminals)
python scripts/start_sitl.py
python -m uav_detection.ground_station
python -m uav_detection.sender --sitl --source path\to\video.mp4
```

### Run Tests

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -p "test_*.py"
```
