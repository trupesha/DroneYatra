# droneYatra 

> A real-time Ground Control Station (GCS) for monitoring 2 drones simultaneously — live GPS tracking, video feeds, and telemetry, built with Python and PySide6.

## Demo
> The demo shows an earlier tkinter version. The current version has a significantly upgraded UI with live video feeds and a Leaflet-based map.

▶️ [Watch on YouTube](https://youtu.be/Tvkr391KYDo?si=hW_MC6krGU9gTqsT)

---

## Features

- **Interactive Leaflet map** — live GPS tracking with color-coded flight path trails for each drone
- **Live video feed** — real-time camera stream per drone via OpenCV (~30 FPS)
- **Real-time telemetry** — battery %, voltage, flight mode, GPS fix, satellite count
- **Dynamic battery bar** — color-coded indicator (green / yellow / red)
- **Debug console** — live log output from MAVSDK connection events
- **Async architecture** — MAVSDK with QThread workers for non-blocking UI
- **Configurable connections** — supports different COM ports and MAVLink system IDs per drone

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python |
| UI Framework | PySide6 (Qt6) |
| Map | Leaflet.js (via QWebEngineView) |
| Drone SDK | MAVSDK |
| Video | OpenCV (cv2) |
| Concurrency | asyncio, QThread |

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/trupesha/droneYatra.git
cd droneYatra
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Configure your drones**

Open `main.py` and update the `drone_configs` section:
```python
self.drone_configs = {
    1: {
        'connection': 'serial://COM5:57600',  # Your first drone's port
        'system_id': 1,
        'video_source': 0  # First camera index
    },
    2: {
        'connection': 'serial://COM12:57600',  # Your second drone's port
        'system_id': 2,
        'video_source': 1  # Second camera index
    }
}
```

**4. Run**
```bash
python main.py
```

---

## Project Structure

```
droneYatra/
├── main.py              # Main application
├── requirements.txt     # Python dependencies
└── README.md
```

---

## License

MIT