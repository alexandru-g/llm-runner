"""This machine's GPU memory, for `ps --json` and `run`'s fit check.

Discrete GPUs: nvidia-smi's totals and free memory, and each process's use.
A Jetson's GPU shares the system's memory, and its nvidia-smi reports
neither, so there the GPU is the machine's memory: total ``MemTotal``, free
``MemAvailable`` (page cache gives way to CUDA allocations), with no use per
process. Everything here is best effort: ``None`` when it can't tell.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

_TIMEOUT = 3


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    total_mib: int | None
    free_mib: int | None
    unified: bool = False           # shares the system's memory (Jetson)

    def as_dict(self) -> dict:
        return {"index": self.index, "name": self.name, "total_mib": self.total_mib,
                "free_mib": self.free_mib, "unified": self.unified}


def is_jetson() -> bool:
    return Path("/etc/nv_tegra_release").exists()


def _smi(*query: str) -> list[list[str]] | None:
    try:
        out = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return [[c.strip() for c in line.split(",")] for line in out.stdout.splitlines() if line]


def _int(s: str) -> int | None:
    try:
        return int(float(s))
    except ValueError:
        return None


def _meminfo() -> dict[str, int]:
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            out[key] = int(rest.split()[0]) // 1024        # kB -> MiB
    except (OSError, ValueError, IndexError):
        pass
    return out


def gpus() -> list[GPU]:
    return read_gpus()


def read_gpus() -> list[GPU]:
    if is_jetson():
        m = _meminfo()
        try:
            name = Path("/proc/device-tree/model").read_text().strip("\x00 \n") or "Jetson"
        except OSError:
            name = "Jetson"
        return [GPU(0, name, m.get("MemTotal"), m.get("MemAvailable"), unified=True)]
    rows = _smi("--query-gpu=index,name,memory.total,memory.free")
    return [GPU(_int(r[0]) or 0, r[1], _int(r[2]), _int(r[3])) for r in rows or [] if len(r) >= 4]


@dataclass(frozen=True)
class Reading:
    """One GPU's state now, for ``/metrics``. ``None`` where it can't tell.

    On a Jetson memory is the machine's (used = MemTotal - MemAvailable),
    power is the GPU+SoC rail (VDD_GPU_SOC) and there is no power limit.
    """
    index: int
    name: str
    unified: bool = False
    total_mib: int | None = None
    used_mib: int | None = None
    utilization: float | None = None     # 0..1
    power_w: float | None = None
    power_limit_w: float | None = None
    temperature_c: float | None = None
    clock_mhz: float | None = None       # SM / GPU core clock


def _float(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:                   # "[N/A]", "[Not Supported]"
        return None


_SMI_READING = ("index,name,memory.total,memory.used,utilization.gpu,power.draw,"
                "power.limit,temperature.gpu,clocks.sm")


def readings(root: Path = Path("/")) -> list[Reading]:
    """Memory, load, power, temperature and clock of each GPU."""
    if (root / "etc/nv_tegra_release").exists():
        return [_jetson_reading(root)]
    out = []
    for r in _smi(f"--query-gpu={_SMI_READING}") or []:
        if len(r) < 9:
            continue
        f = [_float(c) for c in r]
        util = None if f[4] is None else f[4] / 100
        out.append(Reading(_int(r[0]) or 0, r[1], False,
                           None if f[2] is None else int(f[2]),
                           None if f[3] is None else int(f[3]),
                           util, f[5], f[6], f[7], f[8]))
    return out


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip("\x00 \n")
    except OSError:                      # some thermal zones answer EAGAIN
        return None


def _jetson_reading(root: Path) -> Reading:
    m = _meminfo() if root == Path("/") else _meminfo_at(root)
    total, avail = m.get("MemTotal"), m.get("MemAvailable")
    name = _read(root / "proc/device-tree/model") or "Jetson"
    load = None
    for p in ("sys/devices/platform/gpu.0/load", "sys/devices/gpu.0/load"):
        v = _read(root / p)
        if v is not None and _float(v) is not None:
            load = _float(v) / 1000      # per mille
            break
    temp = None
    for z in sorted((root / "sys/class/thermal").glob("thermal_zone*")):
        if _read(z / "type") == "gpu-thermal":
            v = _read(z / "temp")
            temp = None if v is None or _float(v) is None else _float(v) / 1000
            break
    power = None
    for label in sorted((root / "sys/bus/i2c/drivers/ina3221").glob("*/hwmon/hwmon*/in*_label")):
        if _read(label) == "VDD_GPU_SOC":
            n = label.name[2:-len("_label")]
            mv, ma = _read(label.parent / f"in{n}_input"), _read(label.parent / f"curr{n}_input")
            if mv is not None and ma is not None and _float(mv) is not None \
                    and _float(ma) is not None:
                power = _float(mv) * _float(ma) / 1e6
            break
    clock = None
    for f in sorted((root / "sys/class/devfreq").glob("*gpu*/cur_freq")):
        v = _read(f)
        if v is not None and _float(v) is not None:
            clock = _float(v) / 1e6      # Hz -> MHz
            break
    return Reading(0, name, True, total,
                   None if total is None or avail is None else total - avail,
                   load, power, None, temp, clock)


def _meminfo_at(root: Path) -> dict[str, int]:
    out = {}
    for line in (_read(root / "proc/meminfo") or "").splitlines():
        key, _, rest = line.partition(":")
        try:
            out[key] = int(rest.split()[0]) // 1024
        except (ValueError, IndexError):
            pass
    return out


def ram() -> dict | None:
    """The system's memory, ``{"free_mib", "total_mib"}``; None on a Jetson
    (its GPU's memory is the same one) or when it can't tell."""
    if is_jetson():
        return None
    m = _meminfo()
    if "MemAvailable" not in m:
        return None
    return {"free_mib": m["MemAvailable"], "total_mib": m.get("MemTotal")}


# ------------------------------------------------------- choosing cards --
# On a machine with several GPUs a launch gets the fewest cards it fits on
# (`--gpu auto`, the default), or as many as asked for (`--gpu 2x`).

AUTO = "auto"
# What each card past the first costs a model split over them: its own CUDA
# context and compute buffer.
PER_EXTRA_CARD_MIB = 900


def count_of(spec: str | None) -> int | None:
    """``2x`` → 2; None for any other ``--gpu`` value."""
    m = re.fullmatch(r"([1-9]\d*)x", spec or "")
    return int(m[1]) if m else None


def choose(free: dict[int, float], need: float, *, fill: bool = False, split: bool = True,
           count: int | None = None, equal: bool = False) -> list[int] | None:
    """The cards for a launch that needs ``need`` MiB, out of ``{card: MiB
    free}``; None when it fits on none. One card if it fits on one: the
    fullest that will do, so whole cards stay free for big models, or with
    ``fill`` (an engine that sizes itself to the memory it finds) the
    emptiest. Else, with ``split``, the fewest of the emptiest cards.
    ``count``: exactly so many. ``equal``: the engine cuts the model into
    equal parts (tensor parallel), so the fullest card sets the limit, and
    into 2, 4 or 8 of them."""
    emptiest = sorted(free, key=lambda i: (-free[i], i))
    sizes = [count] if count else [n for n in range(1, len(free) + 1)
                                   if n == 1 or split and (not equal or n in (2, 4, 8, 16))]
    for n in sizes:
        if n > len(free):
            break
        if n == 1:
            fits = [i for i in emptiest if free[i] >= need]
            if fits:
                return [fits[0] if fill else min(fits, key=lambda i: (free[i], i))]
            continue
        cards = emptiest[:n]
        room = min(free[i] for i in cards) * n if equal else sum(free[i] for i in cards)
        if room >= need + PER_EXTRA_CARD_MIB * (n - 1):
            return sorted(cards)
    return None


def visible(all_gpus: list[GPU], spec: str | None) -> list[GPU]:
    """The GPUs a launch's cards ("all", "0", "0,1") are."""
    if not spec or spec == "all":
        return all_gpus
    want = {_int(s) for s in spec.split(",")}
    return [g for g in all_gpus if g.index in want]


def process_mib() -> dict[int, int] | None:
    """{pid: MiB of GPU memory} from nvidia-smi; None where it can't say (a
    Jetson, no nvidia-smi)."""
    if is_jetson():
        return None
    rows = _smi("--query-compute-apps=pid,used_memory")
    if rows is None:
        return None
    out: dict[int, int] = {}
    for r in rows:
        if len(r) >= 2 and _int(r[0]) is not None and _int(r[1]) is not None:
            out[_int(r[0])] = out.get(_int(r[0]), 0) + _int(r[1])
    return out


def tree_ram_mib(root: int) -> int | None:
    """System memory (MiB) that ``root`` and its descendants hold and the
    kernel can't take back: a mapped file's pages don't count."""
    kids, total, stack, seen = _children(), 0, [root], set()
    found = False
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        stack.extend(kids.get(p, ()))
        try:
            text = Path(f"/proc/{p}/status").read_text()
        except OSError:
            continue
        for line in text.splitlines():
            key, _, rest = line.partition(":")
            if key in ("RssAnon", "RssShmem"):
                found = True
                total += int(rest.split()[0])
    return total // 1024 if found else None


def _children() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    return kids


def tree_mib(pids: list[int], per_pid: dict[int, int] | None) -> dict[int, int | None]:
    """GPU MiB of each pid with its descendants (vLLM's workers are children)."""
    if per_pid is None:
        return {p: None for p in pids}
    kids = _children()
    out: dict[int, int | None] = {}
    for root in pids:
        total, stack, seen = 0, [root], set()
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            total += per_pid.get(p, 0)
            stack.extend(kids.get(p, ()))
        out[root] = total
    return out
