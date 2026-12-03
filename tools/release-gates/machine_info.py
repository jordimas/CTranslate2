"""Print the machine details of the current runner as JSON (standard library only)."""

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys


def run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_model():
    if sys.platform == "linux":
        for line in open("/proc/cpuinfo"):
            if line.startswith(("model name", "Model name")):
                return line.split(":", 1)[1].strip()
        match = re.search(r"Model name:\s*(.+)", run("lscpu"))
        return match[1].strip() if match else None
    if sys.platform == "darwin":
        return run("sysctl", "-n", "machdep.cpu.brand_string")
    if sys.platform == "win32":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def ram_gb():
    if sys.platform == "linux":
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    if sys.platform == "darwin":
        return round(int(run("sysctl", "-n", "hw.memsize")) / 1024 ** 3, 1)
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong)] + [(f"f{i}", ctypes.c_ulonglong)
                                                          for i in range(6)]
        status = Status(ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return round(status.total / 1024 ** 3, 1)
    return None


def os_name():
    if sys.platform == "linux":
        try:
            fields = dict(line.rstrip().split("=", 1) for line in open("/etc/os-release")
                          if "=" in line)
            return fields["PRETTY_NAME"].strip('"')
        except (OSError, KeyError):
            pass
    if sys.platform == "darwin":
        return "macOS " + platform.mac_ver()[0]
    return platform.platform()


def gpu_name():
    if shutil.which("rocm-smi"):
        match = re.search(r"Card (?:Series|series|Model|model):\s*(.+)",
                          run("rocm-smi", "--showproductname"))
        if match and match[1].strip() != "N/A":
            return match[1].strip()
        for agent in run("rocminfo").split("Agent "):
            name = re.search(r"Marketing Name:\s*(.+)", agent)
            if name and re.search(r"Device Type:\s*GPU", agent):
                return name[1].strip()
    if shutil.which("nvidia-smi"):
        return run("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").split("\n")[0]
    return None


info = {
    "cpu": cpu_model(),
    "cores": os.cpu_count(),
    "ram_gb": ram_gb(),
    "os": os_name(),
    "arch": platform.machine(),
    "gpu": gpu_name(),
    "python": platform.python_version(),
    "environment": os.environ.get("RUNNER_ENVIRONMENT"),
    "load_avg": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None,
}
print(json.dumps(info))
