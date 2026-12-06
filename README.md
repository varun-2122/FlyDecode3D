# FlyDecode3D

Real-time 3D trajectory reconstruction and decoding of fly movement from velocity vectors.

Raw velocity samples `(vx, vy, vz)` go in. A live 3D path, detected movement segments (flight bouts, saccades, pauses) and a decoded message come out.

> **Origin:** this project grew out of a 2D mouse-velocity decoding puzzle (`solve.py`, v0). v0 zeroed `velocity_y`, so it only ever produced a 1D path. FlyDecode3D keeps all three axes, replaces the hard-coded threshold with a data-driven one, and streams everything live.

---

## What is new compared to v0

| Area | v0 (mouse puzzle) | FlyDecode3D |
|---|---|---|
| Dimensions | `velocity_y = 0`, effectively 1D | Full 3D `(x, y, z)` |
| Integration | `cumsum()`, assumes `dt = 1` | Trapezoidal integration with real timestamps |
| Drift | Ignored | Zero-velocity updates at stationary periods |
| Segmentation | Fixed threshold `0.1` | Adaptive threshold (median + k·MAD) with hysteresis |
| Decoding | Manual, by eye | Pluggable decoder (rule-based first, ML later) |
| Visualization | Static matplotlib plots | Live 3D viewer in the browser |
| Interface | Terminal prompt | REST API + WebSocket stream + web UI |

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        A[CSV upload]
        B[Synthetic fly simulator]
    end

    subgraph Backend [Backend: FastAPI]
        C[Ingest and validation]
        D[Core pipeline<br/>integrate, segment, features]
        E[Decoder<br/>rule-based / ML]
        F[Stream gateway<br/>WebSocket]
        G[(Session store)]
    end

    subgraph Frontend [Frontend: Next.js]
        H[3D viewer<br/>React Three Fiber]
        I[Segment timeline]
        J[Decoded output panel]
    end

    A --> C
    B --> C
    C --> D
    D --> E
    D --> G
    E --> G
    D --> F
    E --> F
    F -- live frames --> H
    F -- live segments --> I
    F -- decoded symbols --> J
    G -- REST --> Frontend
```

### Data flow

1. A source (uploaded CSV or the built-in simulator) produces velocity samples.
2. **Ingest** validates the schema and fills missing timestamps from a sampling rate.
3. The **core pipeline** integrates velocity to position, detects segments and extracts per-segment features.
4. The **decoder** maps each segment's features to a symbol and assembles the message.
5. The **stream gateway** replays frames over WebSocket at a configurable speed, so the browser shows the fly moving live.

### Core pipeline (the important part)

**1. Position from velocity (trapezoidal rule)**

$$\mathbf{p}_n = \mathbf{p}_{n-1} + \tfrac{1}{2}\,(\mathbf{v}_n + \mathbf{v}_{n-1})\,\Delta t_n$$

Uses the real `dt` between samples, not a fixed `dt = 1`.

**2. Drift control**

Integrating noisy velocity drifts over time. During stationary periods (speed below the low threshold) the velocity is reset to zero (zero-velocity update), which stops error from accumulating across segments.

**3. Adaptive segmentation**

- Speed: `s = ||v||`, lightly smoothed.
- Threshold: `θ = median(s) + k · MAD(s)`, instead of a hand-picked constant.
- Hysteresis: start a segment above `θ_high`, end it below `θ_low`.
- Cleanup: drop segments shorter than `min_duration`, merge segments separated by gaps shorter than `max_gap`.

**4. Saccade detection (fly specific)**

Flies fly in straight stretches punctuated by rapid body turns (saccades). Heading change rate is computed from the 3D velocity direction, and peaks above a threshold are flagged as saccades.

**5. Segment features**

`duration`, `path_length`, `net_displacement`, `tortuosity` (path length / net displacement), `peak_speed`, `mean_speed`, `azimuth`, `elevation`.

**6. Decoder**

A common `Decoder` interface with two implementations:

- `RuleDecoder`: configurable mapping from features (for example duration buckets, direction) to symbols.
- `MLDecoder` (later): classifier trained on labelled segments.

The encoding scheme depends on the dataset. It is defined in `config/decoder.yaml`, not hard-coded.

---

## API

### REST

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/sessions` | Upload a CSV, returns `session_id` |
| `POST` | `/api/sessions/simulate` | Start a synthetic fly session |
| `GET` | `/api/sessions/{id}/trajectory` | Full 3D path |
| `GET` | `/api/sessions/{id}/segments` | Segments with features |
| `GET` | `/api/sessions/{id}/decoded` | Decoded message |

### WebSocket

`WS /ws/stream/{session_id}?speed=1.0`

```json
{
  "t": 1.254,
  "position": [0.42, -0.10, 0.88],
  "velocity": [0.31, 0.02, 0.05],
  "state": "flight",
  "segment_id": 7,
  "saccade": false,
  "symbol": null
}
```

`symbol` is filled when a segment closes and the decoder assigns it.

### Input CSV format

```csv
t,vx,vy,vz
0.000,0.00,0.00,0.00
0.005,0.12,0.03,0.01
```

`t` is optional. If it is missing, pass `--fs <sampling_rate>`.

---

## Project structure

```
flydecode3d/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app
│   │   ├── api/                 # REST and WebSocket routes
│   │   ├── core/
│   │   │   ├── integrate.py     # trapezoidal integration, ZUPT
│   │   │   ├── segment.py       # adaptive threshold, hysteresis
│   │   │   ├── saccade.py       # heading change detection
│   │   │   └── features.py      # per-segment features
│   │   ├── decoders/
│   │   │   ├── base.py          # Decoder interface
│   │   │   └── rule.py          # rule-based decoder
│   │   ├── simulator/fly.py     # synthetic 3D fly generator
│   │   └── schemas.py           # Pydantic models
│   ├── tests/
│   └── pyproject.toml
├── frontend/
│   ├── app/                     # Next.js app router
│   ├── components/
│   │   ├── FlyScene.tsx         # React Three Fiber scene
│   │   ├── Timeline.tsx         # segment timeline
│   │   └── DecodedPanel.tsx
│   └── lib/useStream.ts         # WebSocket hook
├── config/decoder.yaml
├── data/sample_fly.csv
├── legacy/solve.py              # original v0 mouse script
├── docker-compose.yml
└── README.md
```

---

## Tech stack

| Layer | Choice |
|---|---|
| Backend | Python 3.11, FastAPI, NumPy, SciPy, Pandas, Pydantic |
| Realtime | WebSockets (asyncio) |
| Frontend | Next.js, TypeScript, React Three Fiber, drei, Zustand |
| Testing | pytest, Vitest |
| DevOps | Docker Compose, GitHub Actions |

---

## Getting started

> These commands are the target setup. They work once the backend and frontend are built.

```bash
# backend
cd backend
pip install -e .
uvicorn app.main:app --reload

# frontend
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`, then either upload a CSV or click **Simulate fly**.

Or with Docker:

```bash
docker compose up
```

---

## Roadmap

- [x] v0 mouse velocity script (1D, manual decoding)
- [ ] Core package: 3D integration, adaptive segmentation, features, tests
- [ ] Synthetic fly simulator with known ground truth
- [ ] FastAPI REST and WebSocket streaming
- [ ] Next.js live 3D viewer with segment timeline
- [ ] Rule-based decoder with config file
- [ ] Decoder accuracy report against simulator ground truth
- [ ] Redis Streams between ingest and processing workers
- [ ] Deployment, demo GIF, ML decoder

---

## Testing and validation

The simulator generates a known path and a known message. Tests check that:

- the reconstructed path matches the ground truth within a tolerance,
- segment boundaries are recovered within a few samples,
- the decoder returns the original message.

This gives a measurable accuracy number instead of "looks right in the plot".

---

## Limitations

- Decoding rules depend on how the data was encoded. A new dataset needs a new `decoder.yaml`.
- Integration drift is reduced by zero-velocity updates, not eliminated.
- Thresholds are adaptive but still need tuning on real fly recordings.

---

## License

MIT
