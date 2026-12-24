"""Time and memory measurements, and a description of the machine they were made on."""

import os
import platform
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from importlib.metadata import version

import psutil

LIBRARIES = ("numpy", "tensorflow", "keras", "torch")


def repeat_timing(function: Callable, minimum_seconds: float) -> list[float]:
    """Call the function until the total time is reached. Returns the seconds of each call."""
    durations = []
    while not durations or sum(durations) < minimum_seconds:
        start = time.perf_counter()
        function()
        durations.append(time.perf_counter() - start)
    return durations


def current_memory() -> float:
    """Return the physical memory this process uses now, in MB (millions of bytes)."""
    return psutil.Process().memory_info().rss / 1e6


class PeakMemory:
    """Records the highest memory use while the `with` block runs, in `peak`.

    A second thread reads the memory every 2 ms. The operating system keeps a peak
    value too, but only for the whole life of the process, which would include
    loading the data.
    """

    def __enter__(self):
        self.peak = current_memory()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, current_memory())

    def _watch(self):
        while not self._stop.wait(0.002):
            self.peak = max(self.peak, current_memory())


def describe_machine() -> dict:
    """Describe hardware, software and how busy the machine is. Names no user or computer."""
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return {
        "processor": _processor_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "libraries": {library: version(library) for library in LIBRARIES},
        "on_mains_power": battery.power_plugged if battery else True,
        "processor_load_before_percent": statistics.median(
            psutil.cpu_percent(interval=0.5) for _ in range(5)),
    }


def describe_gpu() -> dict:
    """Describe the NVIDIA GPU and how busy it is, as reported by its driver."""
    def query(fields):
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "--id=0"],
            capture_output=True, text=True, check=True)
        return completed.stdout.strip().split(", ")

    name, memory, driver = query("name,memory.total,driver_version")
    loads = []
    for _ in range(5):
        loads.append(int(query("utilization.gpu")[0]))
        time.sleep(0.5)
    return {"name": name, "memory_mb": int(memory), "driver": driver,
            "load_before_percent": statistics.median(loads)}


def _processor_name() -> str:
    """Return the marketing name. platform.processor() often gives only a model number."""
    if platform.system() == "Windows":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as opened:
            return winreg.QueryValueEx(opened, "ProcessorNameString")[0].strip()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as lines:
            for line in lines:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()
