# Observatory Control Alpha

Unified alpha for antenna control and B210 radio-interferometer operation.

This repository is the first merge point between:

- WT5 / WT5 Ubuntu antenna control
- R_I_mu B210 FX-correlator/interferometer work

The old RTL-SDR power-meter path is intentionally not included in this unified
alpha. Future scan calibration, peaking, and Y-factor work should use B210
channel power products from the interferometer backend.

## Status

This is an alpha integration shell. It is intended to prove shared site/source
configuration and safe coexistence of antenna control and B210 operation before
deeper GUI consolidation.

Implemented now:

- Shared observer/source config via `observatory.ini`
- Antenna connect, disconnect, track selected target, stop, and park
- Sun, Moon, and source position display
- B210/interferometer target sync
- Launch of the existing B210/interferometer GUI from the unified shell
- No RTL-SDR power-meter UI or runtime dependency

Still to integrate:

- Embedded B210 plots inside the unified GUI
- B210 channel-power feed for scan calibration
- B210 channel-power feed for Y-factor measurements
- Shared source editor
- Full WT5 calibration and encoder menus in the unified shell

## Ubuntu Setup

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-tk
python3 -m pip install -r requirements.txt
```

For B210 hardware, install UHD/SoapySDR for your Ubuntu release and verify:

```bash
uhd_find_devices
uhd_usrp_probe
SoapySDRUtil --find
```

Serial controllers should be addressed through stable `/dev/serial/by-id/...`
paths in `observatory.ini`.

## First Run

```bash
cp observatory.ini.example observatory.ini
python3 main.py --config observatory.ini
```

Edit `observatory.ini` before field use:

- observer latitude/longitude
- East/West serial by-id paths
- antenna limits and park positions
- source list
- tracking tolerances and speeds

## Repository Layout

- `main.py` - unified app entry point
- `observatory_control/unified_gui.py` - first unified GUI shell
- `observatory_control/antenna/` - antenna protocol, safety, config, astronomy helpers
- `observatory_control/interferometer/` - B210 FX-correlator/interferometer code
- `observatory.ini.example` - shared alpha config

## Run Command

```bash
python3 main.py --config observatory.ini
```

