"""Unified observatory-control alpha GUI.

This is deliberately a conservative alpha shell. It shares the source/site
model, owns antenna tracking/parking, and launches the B210 interferometer
window without carrying the old RTL-SDR power meter forward.
"""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Callable, Optional

from . import __version__
from .antenna.ri_antenna import AntennaConfig, Position, SafeAntenna, SafetyError
from .antenna.ri_astro import TargetPosition, local_sidereal_time, moon_position, source_position
from .antenna.ri_config import SiteConfig, SourceConfig, load_configs, load_site_config, load_sources
from .antenna.ri_logging import EventLogger
from .antenna.ri_solar import sun_position


class AntennaView(ttk.LabelFrame):
    def __init__(self, parent: tk.Misc, name: str) -> None:
        super().__init__(parent, text=name, padding=8)
        self.name = name
        self.status_var = tk.StringVar(value="DISCONNECTED")
        self.az_var = tk.StringVar(value="--")
        self.el_var = tk.StringVar(value="--")
        self.message_var = tk.StringVar(value="")

        ttk.Label(self, textvariable=self.status_var).grid(row=0, column=0, columnspan=2, sticky="e")
        ttk.Label(self, text="AZ").grid(row=1, column=0, sticky="w")
        ttk.Label(self, textvariable=self.az_var, font=("TkDefaultFont", 13)).grid(row=1, column=1, sticky="e")
        ttk.Label(self, text="EL").grid(row=2, column=0, sticky="w")
        ttk.Label(self, textvariable=self.el_var, font=("TkDefaultFont", 13)).grid(row=2, column=1, sticky="e")
        ttk.Label(self, textvariable=self.message_var, foreground="red", wraplength=360).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0)
        )
        self.columnconfigure(1, weight=1)

    def update_position(self, position: Optional[Position]) -> None:
        if position is None:
            self.az_var.set("--")
            self.el_var.set("--")
            return
        self.az_var.set(f"{position.azimuth:0.2f}")
        self.el_var.set(f"{position.elevation:0.2f}")

    def set_status(self, status: str, message: str = "") -> None:
        self.status_var.set(status)
        self.message_var.set(message)


class ObservatoryControlApp(tk.Tk):
    def __init__(self, config_path: str) -> None:
        super().__init__()
        self.title(f"Observatory Control Alpha {__version__}")
        self.geometry("1180x720")
        self.minsize(1040, 620)

        self.config_path = Path(config_path)
        self.site: SiteConfig = load_site_config(self.config_path)
        self.sources: dict[str, SourceConfig] = load_sources(self.config_path)
        self.antenna_configs: dict[str, AntennaConfig] = load_configs(self.config_path)
        self.event_log = EventLogger(self.config_path.parent, self.site.log_retention_days, self.site.log_level)
        self.event_log.info("APP_START", version=__version__, config=str(self.config_path))

        self.sessions: dict[str, SafeAntenna] = {}
        self.events: queue.Queue[tuple[str, Callable, object]] = queue.Queue()
        self.tracking_stop = threading.Event()
        self.motion_stop = threading.Event()
        self.tracking_thread: Optional[threading.Thread] = None
        self.interferometer_process: Optional[subprocess.Popen] = None
        self.current_target: Optional[TargetPosition] = None

        self.target_mode_var = tk.StringVar(value=self.site.selected_source or "Sun")
        self.target_var = tk.StringVar(value="Target --")
        self.ha_var = tk.StringVar(value="HA --")
        self.sun_var = tk.StringVar(value="Sun AZ -- EL --")
        self.moon_var = tk.StringVar(value="Moon AZ -- EL --")
        self.time_var = tk.StringVar(value="Local --")
        self.status_var = tk.StringVar(value="Load config, connect antennas, then select a target.")
        self.interferometer_var = tk.StringVar(value="B210/interferometer stopped")

        self.protocol("WM_DELETE_WINDOW", self.close)
        self.build_ui()
        self.after(100, self.process_events)
        self.after(1000, self.periodic_refresh)

    def build_ui(self) -> None:
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Connect Antennas", command=self.connect_antennas).pack(side="left")
        ttk.Button(top, text="Disconnect", command=self.disconnect_antennas).pack(side="left", padx=(6, 0))
        ttk.Button(top, text="Track", command=self.start_tracking).pack(side="left", padx=(18, 0))
        ttk.Button(top, text="Stop Track", command=self.stop_tracking).pack(side="left", padx=(6, 0))
        ttk.Button(top, text="Park", command=self.park_antennas).pack(side="left", padx=(6, 0))
        ttk.Button(top, text="STOP ALL", command=self.stop_all).pack(side="left", padx=(18, 0))

        targets = ["Sun", "Moon", *sorted(self.sources)]
        ttk.Label(top, text="Target").pack(side="left", padx=(24, 4))
        ttk.Combobox(top, textvariable=self.target_mode_var, values=targets, width=22, state="readonly").pack(side="left")
        ttk.Button(top, text="Sync Target To B210", command=self.sync_target_to_interferometer).pack(side="left", padx=(18, 0))
        ttk.Button(top, text="Open B210 Interferometer", command=self.open_interferometer).pack(side="left", padx=(6, 0))

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        overview = ttk.Frame(notebook, padding=10)
        antennas = ttk.Frame(notebook, padding=10)
        interferometer = ttk.Frame(notebook, padding=10)
        sources = ttk.Frame(notebook, padding=10)
        notebook.add(overview, text="Overview")
        notebook.add(antennas, text="Antennas")
        notebook.add(interferometer, text="B210 / Interferometer")
        notebook.add(sources, text="Sources")

        ttk.Label(overview, textvariable=self.target_var, font=("TkDefaultFont", 12, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(overview, textvariable=self.ha_var).grid(row=1, column=0, sticky="w", pady=(2, 10))
        ttk.Label(overview, textvariable=self.sun_var).grid(row=2, column=0, sticky="w")
        ttk.Label(overview, textvariable=self.moon_var).grid(row=3, column=0, sticky="w", pady=(2, 0))
        ttk.Label(overview, textvariable=self.time_var).grid(row=4, column=0, sticky="w", pady=(12, 0))
        ttk.Label(overview, textvariable=self.status_var, foreground="blue", wraplength=700).grid(
            row=5, column=0, sticky="w", pady=(14, 0)
        )

        self.antenna_views: dict[str, AntennaView] = {}
        for col, name in enumerate(self.antenna_configs):
            view = AntennaView(antennas, name)
            view.grid(row=0, column=col, sticky="nsew", padx=6)
            antennas.columnconfigure(col, weight=1)
            self.antenna_views[name] = view

        ttk.Label(
            interferometer,
            text="The unified alpha uses the B210/interferometer backend for future power, scan, and Y-factor work. "
            "RTL-SDR support is intentionally not included here.",
            wraplength=850,
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(interferometer, textvariable=self.interferometer_var).grid(row=1, column=0, sticky="w", pady=(12, 0))
        ttk.Button(interferometer, text="Open B210 Interferometer", command=self.open_interferometer).grid(
            row=2, column=0, sticky="w", pady=(12, 0)
        )

        tree = ttk.Treeview(sources, columns=("ra", "dec", "flux"), show="headings", height=18)
        tree.heading("ra", text="RA h")
        tree.heading("dec", text="Dec deg")
        tree.heading("flux", text="Flux 4800 MHz")
        tree.grid(row=0, column=0, sticky="nsew")
        sources.rowconfigure(0, weight=1)
        sources.columnconfigure(0, weight=1)
        for source in sorted(self.sources.values(), key=lambda item: item.name.lower()):
            tree.insert("", "end", values=(f"{source.ra_hours:0.5f}", f"{source.dec_degrees:0.3f}", f"{source.flux_4800_mhz:0.1f}"), text=source.name)
            tree.set(tree.get_children()[-1], "ra", f"{source.name}  {source.ra_hours:0.5f}")

    def compute_target(self) -> TargetPosition:
        selected = self.target_mode_var.get()
        if selected == "Sun":
            sun = sun_position(self.site.latitude, self.site.longitude)
            return TargetPosition("Sun", sun.azimuth, sun.elevation)
        if selected == "Moon":
            return moon_position(self.site.latitude, self.site.longitude)
        source = self.sources.get(selected)
        if not source:
            raise RuntimeError(f"Unknown source: {selected}")
        return source_position(source.name, source.ra_hours, source.dec_degrees, self.site.latitude, self.site.longitude)

    def connect_antennas(self) -> None:
        def work() -> dict[str, SafeAntenna]:
            connected: dict[str, SafeAntenna] = {}
            for name, config in self.antenna_configs.items():
                if name in self.sessions:
                    connected[name] = self.sessions[name]
                    continue
                session = SafeAntenna(config)
                session.update_oled("OBSCTRL", activity="STOPPED")
                connected[name] = session
            return connected

        self.status_var.set("Connecting antennas...")
        self.run_worker(work, self.finish_connect, self.show_error)

    def finish_connect(self, sessions: dict[str, SafeAntenna]) -> None:
        self.sessions.update(sessions)
        for name, session in self.sessions.items():
            self.antenna_views[name].set_status("STOPPED")
            self.antenna_views[name].update_position(session.last_position)
        self.status_var.set("Antennas connected.")
        self.event_log.info("CONNECT_OK", antennas=list(self.sessions))

    def disconnect_antennas(self) -> None:
        self.stop_tracking()
        self.stop_all()
        for name, session in list(self.sessions.items()):
            try:
                session.close()
            except Exception as exc:
                self.event_log.warn("DISCONNECT_WARN", antenna=name, error=str(exc))
            self.antenna_views[name].set_status("DISCONNECTED")
            self.antenna_views[name].update_position(None)
        self.sessions.clear()
        self.status_var.set("Antennas disconnected.")
        self.event_log.info("DISCONNECT_OK")

    def start_tracking(self) -> None:
        if not self.sessions:
            self.status_var.set("Connect antennas before tracking.")
            return
        self.stop_tracking()
        self.tracking_stop.clear()
        self.tracking_thread = threading.Thread(target=self.tracking_loop, daemon=True)
        self.tracking_thread.start()
        self.event_log.info("TRACK_START", target=self.target_mode_var.get())

    def stop_tracking(self) -> None:
        self.tracking_stop.set()
        for view in self.antenna_views.values():
            if view.status_var.get() in {"TRACKING", "SLEWING"}:
                view.set_status("STOPPED")

    def tracking_loop(self) -> None:
        while not self.tracking_stop.is_set():
            try:
                target = self.compute_target()
                self.queue(self.apply_target_display, target)
                self.slew_sessions(target, "TRACKING", self.tracking_stop)
            except Exception as exc:
                self.event_log.error("TRACK_FAULT", error=str(exc))
                self.queue(self.show_error, str(exc))
                break
            time.sleep(max(0.2, self.site.track_interval_seconds))

    def park_antennas(self) -> None:
        if not self.sessions:
            self.status_var.set("Connect antennas before parking.")
            return
        self.stop_tracking()

        def work() -> None:
            for name, session in self.sessions.items():
                self.queue(self.antenna_views[name].set_status, "PARKING")
                self.slew_one(session, session.config.park_az, session.config.park_el, "PARKING", self.motion_stop)
                session.close()
            return None

        self.motion_stop.clear()
        self.status_var.set("Parking antennas...")
        self.event_log.info("PARK_START")
        self.run_worker(work, lambda _result: self.finish_park(), self.show_error)

    def finish_park(self) -> None:
        for name in list(self.sessions):
            self.antenna_views[name].set_status("PARKED")
        self.sessions.clear()
        self.status_var.set("Parked and disconnected.")
        self.event_log.info("PARK_OK")

    def slew_sessions(self, target: TargetPosition, activity: str, stop_event: threading.Event) -> None:
        threads: list[threading.Thread] = []
        errors: list[str] = []
        lock = threading.Lock()

        def worker(name: str, session: SafeAntenna) -> None:
            try:
                self.queue(self.antenna_views[name].set_status, activity)
                self.slew_one(session, target.azimuth, target.elevation, activity, stop_event)
            except Exception as exc:
                with lock:
                    errors.append(f"{name}: {exc}")

        for name, session in self.sessions.items():
            thread = threading.Thread(target=worker, args=(name, session), daemon=True)
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
        if errors:
            raise RuntimeError("; ".join(errors))

    def slew_one(self, session: SafeAntenna, azimuth: float, elevation: float, activity: str, stop_event: threading.Event) -> Position:
        name = session.config.name

        def progress(position: Position) -> None:
            self.queue(self.antenna_views[name].update_position, position)
            session.update_oled_position(azimuth, elevation, activity)

        try:
            session.update_oled("OBSCTRL", azimuth, elevation, activity)
            position = session.guarded_slew_to(
                azimuth,
                elevation,
                session.config.az_track_speed,
                session.config.el_track_speed,
                stop_event,
                self.site.az_track_tolerance_degrees,
                self.site.el_track_tolerance_degrees,
                self.site.az_stop_tolerance_degrees,
                self.site.el_stop_tolerance_degrees,
                self.site.az_slow_speed,
                self.site.el_slow_speed,
                self.site.az_slow_threshold_degrees,
                self.site.el_slow_threshold_degrees,
                progress,
            )
            self.queue(self.antenna_views[name].update_position, position)
            return position
        except SafetyError:
            session.stop_all()
            raise

    def stop_all(self) -> None:
        self.motion_stop.set()
        self.tracking_stop.set()
        for name, session in self.sessions.items():
            try:
                session.stop_all()
                session.update_oled_activity("STOPPED")
                self.antenna_views[name].set_status("STOPPED")
            except Exception as exc:
                self.antenna_views[name].set_status("FAULT", str(exc))
                self.event_log.error("STOP_FAULT", antenna=name, error=str(exc))

    def sync_target_to_interferometer(self) -> None:
        try:
            target_name = self.target_mode_var.get()
            settings_path = Path.home() / ".radio_interferometer_iota_settings.json"
            settings = {}
            if settings_path.exists():
                settings = json.loads(settings_path.read_text(encoding="utf-8"))
            settings["observer_lat_deg"] = f"{self.site.latitude:0.6f}"
            settings["observer_lon_deg"] = f"{self.site.longitude:0.6f}"
            if target_name in {"Sun", "Moon"}:
                settings["target_mode"] = target_name
            else:
                source = self.sources[target_name]
                settings["target_mode"] = "Manual RA/DEC"
                settings["ra_hours"] = f"{source.ra_hours:0.8f}"
                settings["dec_deg"] = f"{source.dec_degrees:0.6f}"
            settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
            self.status_var.set(f"Synced {target_name} to B210/interferometer settings.")
            self.event_log.info("INTERFEROMETER_TARGET_SYNC", target=target_name, settings=str(settings_path))
        except Exception as exc:
            self.show_error(f"Could not sync target to B210 settings: {exc}")

    def open_interferometer(self) -> None:
        if self.interferometer_process and self.interferometer_process.poll() is None:
            self.interferometer_var.set("B210/interferometer already running")
            return
        self.sync_target_to_interferometer()
        command = [
            sys.executable,
            "-c",
            "from observatory_control.interferometer.gui import main; main()",
        ]
        self.interferometer_process = subprocess.Popen(command, cwd=str(Path(__file__).resolve().parents[1]))
        self.interferometer_var.set("B210/interferometer running")
        self.event_log.info("INTERFEROMETER_OPEN")

    def apply_target_display(self, target: TargetPosition) -> None:
        self.current_target = target
        self.target_var.set(f"{target.name} AZ {target.azimuth:0.2f} EL {target.elevation:0.2f}")
        self.ha_var.set(f"HA {self.source_hour_angle_text(target.name)}")

    def source_hour_angle_text(self, name: str) -> str:
        source = self.sources.get(name)
        if not source:
            return "--"
        lst = local_sidereal_time(self.site.longitude, datetime.now(timezone.utc))
        ha = (lst - source.ra_hours + 12.0) % 24.0 - 12.0
        sign = "+" if ha >= 0 else "-"
        ha_abs = abs(ha)
        hours = int(ha_abs)
        minutes = int(round((ha_abs - hours) * 60))
        return f"{sign}{hours:02d}:{minutes:02d}"

    def periodic_refresh(self) -> None:
        try:
            target = self.compute_target()
            self.apply_target_display(target)
            sun = sun_position(self.site.latitude, self.site.longitude)
            moon = moon_position(self.site.latitude, self.site.longitude)
            self.sun_var.set(f"Sun AZ {sun.azimuth:0.2f} EL {sun.elevation:0.2f}")
            self.moon_var.set(f"Moon AZ {moon.azimuth:0.2f} EL {moon.elevation:0.2f}")
            now = datetime.now().astimezone()
            self.time_var.set(f"Local {now:%Y-%m-%d %H:%M:%S %Z}   UTC {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}")
            if self.interferometer_process and self.interferometer_process.poll() is not None:
                self.interferometer_var.set("B210/interferometer stopped")
        except Exception as exc:
            self.status_var.set(str(exc))
        self.after(1500, self.periodic_refresh)

    def queue(self, callback: Callable, payload: object) -> None:
        self.events.put(("ok", callback, payload))

    def run_worker(self, work: Callable, on_success: Callable, on_error: Callable) -> None:
        def target() -> None:
            try:
                self.events.put(("ok", on_success, work()))
            except Exception as exc:
                self.events.put(("error", on_error, str(exc)))

        threading.Thread(target=target, daemon=True).start()

    def process_events(self) -> None:
        while True:
            try:
                kind, callback, payload = self.events.get_nowait()
            except queue.Empty:
                break
            callback(payload)
        self.after(100, self.process_events)

    def show_error(self, text: str) -> None:
        self.status_var.set(text)
        self.event_log.error("GUI_ERROR", error=text)

    def close(self) -> None:
        try:
            self.event_log.info("APP_STOP")
            self.stop_all()
            for session in self.sessions.values():
                session.close()
            if self.interferometer_process and self.interferometer_process.poll() is None:
                self.interferometer_process.terminate()
        finally:
            self.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch unified observatory-control alpha.")
    parser.add_argument("--config", default="observatory.ini", help="Config file. Default: observatory.ini")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = ObservatoryControlApp(args.config)
    app.mainloop()


if __name__ == "__main__":
    main()
