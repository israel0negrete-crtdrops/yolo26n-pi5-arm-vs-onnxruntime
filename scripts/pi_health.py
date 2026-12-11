"""Standalone stand-in for the small health helper the sustained test imported
from our lab code (edge_lab.sysinfo). Same function names and the same readings
on a Raspberry Pi: vcgencmd for temperature, throttling flags and the ARM clock,
psutil for the reported CPU frequency, memory and load.

The only change in sostenida_arm.py is its import line:
    from edge_lab import sysinfo   ->   import pi_health as sysinfo
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil


def _iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now(timezone.utc)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def run_command(cmd: str, timeout: int = 30) -> dict[str, Any]:
    """Runs a command and returns code, stdout and stderr. Never raises."""
    try:
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout,
                              check=False, env={**os.environ, "LC_ALL": "C"})
        return {"cmd": cmd, "rc": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
    except subprocess.TimeoutExpired as exc:
        return {"cmd": cmd, "rc": None, "stdout": exc.stdout or "", "stderr": "TIMEOUT"}


def read_temperature_c() -> float | None:
    if shutil.which("vcgencmd"):
        m = re.search(r"temp=([\d.]+)", run_command("vcgencmd measure_temp", timeout=5)["stdout"])
        if m:
            return float(m.group(1))
    readings = []
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            readings.append(int((z / "temp").read_text().strip()) / 1000.0)
        except (OSError, ValueError):
            continue
    return max(readings) if readings else None


def read_throttled() -> str | None:
    if not shutil.which("vcgencmd"):
        return None
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", run_command("vcgencmd get_throttled", timeout=5)["stdout"])
    return m.group(1) if m else None


def throttled_flags(value: str | None) -> dict[str, bool] | None:
    """Bits of `vcgencmd get_throttled`, as documented by Raspberry Pi."""
    if value is None:
        return None
    v = int(value, 16)
    return {
        "under_voltage_now": bool(v & 0x1),
        "freq_capped_now": bool(v & 0x2),
        "throttled_now": bool(v & 0x4),
        "soft_temp_limit_now": bool(v & 0x8),
        "under_voltage_since_boot": bool(v & 0x10000),
        "freq_capped_since_boot": bool(v & 0x20000),
        "throttled_since_boot": bool(v & 0x40000),
        "soft_temp_limit_since_boot": bool(v & 0x80000),
    }


def read_cpu_freq_mhz() -> float | None:
    try:
        f = psutil.cpu_freq()
    except Exception:
        return None
    return round(f.current, 1) if f else None


def health_snapshot() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    try:
        load = os.getloadavg()
    except OSError:
        load = (None, None, None)
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    throttled = read_throttled()
    return {
        "timestamp": _iso(),
        "architecture": platform.machine(),
        "mem_total_bytes": vm.total,
        "mem_available_bytes": vm.available,
        "load_1m": load[0],
        "load_5m": load[1],
        "load_15m": load[2],
        "temperature_c": read_temperature_c(),
        "cpu_freq_mhz": read_cpu_freq_mhz(),
        "governor": governor.read_text().strip() if governor.exists() else None,
        "throttled_raw": throttled,
        "throttled": throttled_flags(throttled),
        "boot_time": _iso(datetime.fromtimestamp(psutil.boot_time(), timezone.utc)),
    }
