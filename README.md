# Phase Engine

**Date:** 2026-03-03  
**Version:** 1.3.0  

**Phase Engine** aims to turn several `ka9q-radio` receivers into one coherent, steerable array. **It does not do that yet.** Today it works as a proxy: a client such as `hf-timestd` opens a channel through it as it would through a `radiod`, and Phase Engine opens that channel on every receiver and sends one stream back.

## What works today, and what does not

| Part | State |
| --- | --- |
| Opening channels through the proxy, status multicast, restoring channels after a restart | Works |
| Lining up the receivers' samples in time | **Missing.** Each pass takes whatever each receiver has buffered and lines it up by position, so the offset between antennas changes with packet arrival |
| Lining up the receivers' phases | **Missing.** The combiner can apply a fixed calibration, but nothing measures one |
| Combining for a client | Always `mrc`, and its weights carry no phase, so two antennas in opposite phase cancel |
| Beam steering, MVDR and nulling | The weight calculations exist, and the plotting tool uses the same geometry. A client cannot ask for them, and without alignment they would not steer anything |

Do not use the combined stream for a measurement. [The multi-antenna plan](docs/MULTI_ANTENNA_PHASING_PLAN.md) gives the evidence line by line and the work that would change each "missing" above. The sections below describe the design; where one goes beyond this table, the table holds.

## System Architecture (the design)

Phase Engine operates as a "middlebox" transparently closing the loop between the client application and the physical SDRs.

```mermaid
sequenceDiagram
    participant C as Client (e.g. hf-timestd)
    participant PE as Phase Engine Proxy
    participant R as radiod Cluster (North, East, Center)
    
    Note over C,PE: 1. The Request (Control Plane)
    C->>PE: UDP TLV: Create Channel (10 MHz, target="WWV", method="mvdr")
    PE-->>C: UDP TLV ACK: OK, Assigned SSRC 1000
    
    Note over PE,R: 2. The Fan-Out
    PE->>R: UDP TLV: Create Channel (10 MHz) on all antennas
    
    Note over R,PE: 3. The Ingress Data Plane
    R-->>PE: Multicast RTP IQ (Antenna North)
    R-->>PE: Multicast RTP IQ (Antenna East)
    R-->>PE: Multicast RTP IQ (Antenna Center)
    
    Note over PE,PE: 4. DSP Beamforming
    PE->>PE: Align time-stamps & apply steering weights (planned)
    
    Note over PE,C: 5. The Egress Data Plane
    PE-->>C: RTP IQ (SSRC 1000) - one combined float32 stream
```

### The Control Plane (The Proxy)
- **Status Multicaster**: Broadcasts binary TLV status packets on a configurable multicast group (default `239.99.1.1`) so `ka9q-python` clients can `discover_channels()` and learn the assigned output stream address.
- **TLV Server**: Listens for standard `ka9q-radio` CMD packets on UDP port 5006. When a client sends `{SSRC, FREQ, PRESET, SAMPLE_RATE}`, the engine assigns a deterministic output multicast address (derived from SSRC), lazily opens physical channels on all radiod sources, and echoes the assigned address back in the STATUS ACK. Clients never supply a destination address — phase-engine always assigns it.

### The Data Plane (DSP & Egress)
- **Ingress**: Pulls raw `complex64` RTP streams from the physical radios.
- **DSP Combiner**: Combines the streams. The design calculates steering vectors from the transmitter's location and the array geometry; today a client gets `mrc` without alignment.
- **Egress**: Packages the mathematically combined `numpy` array back into standard RTP UDP packets and pushes them to the client.

## Design Philosophy: Python "Power of 10"

This daemon operates in a continuous, high-throughput environment alongside physical GPSDO-locked hardware. To ensure deterministic reliability, the codebase adheres to a Python-adapted version of the "Power of 10" rules:

1. **Strict Type Hinting**: Full type annotation coverage enforced via `mypy` to prevent subtle casting errors in DSP math.
2. **No Catch-All Exceptions**: Bare `except:` blocks are forbidden. All exceptions (e.g., `OSError`, `ValueError`) are caught explicitly to prevent background threads from silently swallowing critical errors or OS signals.
3. **Immutable Data Structures**: Control messages and configurations use `@dataclass(frozen=True)` to prevent accidental state mutation across multi-threaded data planes.
4. **Dependency Isolation**: Strict enforcement of `venv` to prevent "floating" dependency versions (especially for NumPy/SciPy) from altering matrix solver behaviors.

## Features

- **Transparent Integration**: Clients using `ka9q-python` open channels without modification.
- **Extended Spatial API (planned)**: the client library accepts these geographic extensions; the server does not act on them yet:
  ```python
  # Standard ka9q-python channel creation
  channel = control.create_channel(
      frequency_hz=10e6,
      preset="iq",
      # Phase Engine spatial extensions:
      reception_mode="focus",    # Beam toward target
      target="WWV",              # Station name or Lat/Lon
      null_targets=["BPM"],      # Interference to null
      combining_method="mvdr",   # Use Capon beamforming
  )
  ```
- **DSP methods in the combiner** (a client gets `mrc` whatever it asks for):
  - `mrc` (Maximum Ratio Combining): meant for white noise. The present weights ignore phase and favour the weaker antenna.
  - `egc` (Equal Gain Combining): Aligns phases but ignores amplitude.
  - `selection`: Simply selects the antenna with the highest raw SNR.
  - `focus` / `beamform`: Standard delay-and-sum spatial matched filter.
  - `mvdr` / `adaptive`: Minimum Variance Distortionless Response. Holds unity gain on the target while it minimises everything else.

## Setup & Configuration

**IMPORTANT: Development Requirements**
- You MUST use a Python virtual environment (`venv`) for all development, testing, and execution.
- Do NOT use global installations of `pip` dependencies. This project requires strict isolation to prevent conflicts with system packages or other projects.

> **Note:** `status_address` in `config/phase-engine.toml` must be a multicast IP (e.g. `239.99.1.1`), not a hostname. Hostnames are rejected by the internal socket layer.

### Standard Setup

1. **Create and activate a virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate
```

2. **Install dependencies:**
```bash
pip install -e .[dev,plot]
```

3. **Define your array geometry** in `phase-engine.toml`. Antenna positions are specified in meters relative to the phase center (ENU coordinate system).
4. **Specify your QTH** (latitude/longitude) so the engine can accurately calculate true geographic bearings to shortwave transmitters.
5. Start the daemon:
```bash
phase-engine daemon --config config/phase-engine.toml
```

### Production Deployment (systemd)

For long-running environments, it is recommended to install `phase-engine` as a `systemd` service so it starts automatically alongside your physical `radiod` instances.

An installation script is provided to set up a dedicated `phase-engine` user, create the virtual environment in `/opt/phase-engine`, and install the systemd unit file.

1. **Run the install script as root:**
```bash
sudo ./install.sh
```

2. **Configure your array geometry:**
```bash
sudo nano /etc/phase-engine/config.toml
```

3. **Start and enable the service:**
```bash
sudo systemctl enable phase-engine
sudo systemctl start phase-engine
```

4. **Monitor the logs:**
```bash
sudo journalctl -u phase-engine -f
```

## Array Pattern Visualization Tool

Phase Engine includes a built-in CLI tool to generate high-resolution polar plots of your theoretical array radiation pattern based on your physical layout and DSP configuration.

```bash
# Plot the MVDR beam pattern targeting WWV while nulling BPM
phase-engine plot --config config/phase-engine.toml \
                  --freq 10e6 \
                  --method mvdr \
                  --target "WWV,40.6780,-105.0470" \
                  --null "BPM,34.9500,109.5330" \
                  --out pattern_wwv.png
```

For detailed mathematical documentation on the Geographic Bearing and Steering Vector logic, see `docs/GEOMETRY_MATH.md`.
