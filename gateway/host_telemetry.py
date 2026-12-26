"""
Sonde hôte : CPU, mémoire, réseau, disques et processus, sans dépendance.

Linux lit `/proc` et `/sys` ; macOS (poste de développement) interroge les
outils du système, au mieux. Un champ illisible vaut None et ne prive pas des
autres. Les fonctions `parse_*` sont pures ; `HostProbe` garde les compteurs du
relevé précédent, dont se déduisent pourcentages et débits.

Tout est synchrone et doit tourner hors de la boucle asyncio
(`asyncio.to_thread`). Partagé avec le node-agent : aucun import de configuration.
"""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

_SECTOR_BYTES = 512  # unité fixe de /proc/diskstats, quel que soit le disque
_COMMAND_TIMEOUT_SECONDS = 2.0
_T = TypeVar("_T")

Counters = dict[str, tuple[int, int]]


@dataclass(frozen=True)
class ProcessSample:
    """Temps CPU cumulé et mémoire résidente ; `identity` distingue un PID réutilisé."""

    identity: str
    cpu_seconds: float
    rss_bytes: int | None


# ── Analyse Linux ─────────────────────────────────────────────────────────────

def parse_proc_stat(text: str) -> tuple[int, int] | None:
    """(ticks occupés, ticks totaux) de la ligne « cpu » ; iowait compte comme repos."""
    for line in text.splitlines():
        if line.startswith("cpu "):
            # guest et guest_nice sont déjà inclus dans user et nice.
            ticks = [int(value) for value in line.split()[1:9]]
            if len(ticks) < 4:
                return None
            idle = ticks[3] + (ticks[4] if len(ticks) > 4 else 0)
            return sum(ticks) - idle, sum(ticks)
    return None


def parse_meminfo(text: str) -> dict[str, int]:
    """Valeurs de /proc/meminfo, en octets."""
    result: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"(\w+):\s+(\d+) kB$", line.strip())
        if match:
            result[match.group(1)] = int(match.group(2)) * 1024
    return result


def parse_net_dev(text: str) -> Counters:
    """Octets (reçus, émis) cumulés par interface, hors boucle locale."""
    result: Counters = {}
    for line in text.splitlines():
        name, separator, rest = line.partition(":")
        fields = rest.split()
        name = name.strip()
        if (
            separator
            and len(fields) >= 9
            and name != "lo"
            and fields[0].isdigit()
            and fields[8].isdigit()
        ):
            result[name] = (int(fields[0]), int(fields[8]))
    return result


def parse_diskstats(text: str) -> Counters:
    """Octets (lus, écrits) cumulés par périphérique bloc."""
    result: Counters = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 10 and fields[5].isdigit() and fields[9].isdigit():
            result[fields[2]] = (
                int(fields[5]) * _SECTOR_BYTES, int(fields[9]) * _SECTOR_BYTES
            )
    return result


def parse_pid_stat(text: str, clock_ticks: int, page_size: int) -> ProcessSample | None:
    """/proc/<pid>/stat ; le nom entre parenthèses peut contenir des espaces."""
    fields = text.rpartition(")")[2].split()
    if len(fields) < 22:
        return None
    return ProcessSample(
        identity=fields[19],  # starttime
        cpu_seconds=(int(fields[11]) + int(fields[12])) / clock_ticks,
        rss_bytes=int(fields[21]) * page_size,
    )


# ── Analyse macOS ─────────────────────────────────────────────────────────────

def parse_vm_stat(text: str) -> int | None:
    """Mémoire récupérable sans pagination (libre + inactive), en octets."""
    size = re.search(r"page size of (\d+) bytes", text)
    pages = dict(re.findall(r'^"?([\w -]+)"?:\s+(\d+)\.', text, re.MULTILINE))
    if not size or "Pages free" not in pages or "Pages inactive" not in pages:
        return None
    return (int(pages["Pages free"]) + int(pages["Pages inactive"])) * int(size.group(1))


def parse_swapusage(text: str) -> tuple[int, int] | None:
    """(total, utilisé) de `sysctl vm.swapusage`, en octets."""
    units = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}
    found = {
        key: int(float(value.replace(",", ".")) * units[unit])
        for key, value, unit in re.findall(r"(total|used) = ([\d.,]+)([KMG])", text)
    }
    if "total" not in found or "used" not in found:
        return None
    return found["total"], found["used"]


def parse_netstat(text: str) -> Counters:
    """`netstat -ibn` : seules les lignes <Link#N> portent les compteurs physiques."""
    result: Counters = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 10 or not fields[2].startswith("<Link#") or fields[0].startswith("lo"):
            continue
        # Une interface sans adresse a une colonne de moins : compter depuis la fin.
        received, sent = fields[-5], fields[-2]
        if received.isdigit() and sent.isdigit():
            result[fields[0]] = (int(received), int(sent))
    return result


def parse_ioreg(text: str) -> Counters:
    """Octets (lus, écrits) de chaque pilote de stockage bloc."""
    result: Counters = {}
    for line in text.splitlines():
        read = re.search(r'"Bytes \(Read\)"=(\d+)', line)
        written = re.search(r'"Bytes \(Write\)"=(\d+)', line)
        if read and written:
            result[f"disk{len(result)}"] = (int(read.group(1)), int(written.group(1)))
    return result


def _parse_ps_time(raw: str) -> float:
    """« [[JJ-]HH:]MM:SS[.cc] » → secondes."""
    days, _, clock = raw.rpartition("-")
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds + (int(days) * 86400 if days else 0)


def parse_ps(text: str) -> dict[int, ProcessSample]:
    """`ps -o pid=,rss=,time=,lstart=` : RSS en kio."""
    result: dict[int, ProcessSample] = {}
    for line in text.splitlines():
        fields = line.split(None, 3)
        if len(fields) < 4 or not fields[0].isdigit() or not fields[1].isdigit():
            continue
        try:
            cpu = _parse_ps_time(fields[2])
        except ValueError:
            continue
        result[int(fields[0])] = ProcessSample(fields[3], cpu, int(fields[1]) * 1024)
    return result


# ── Lecture ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RawHost:
    """Compteurs bruts d'un relevé ; None = illisible."""

    cpu: tuple[int, int] | None = None
    memory_total: int | None = None
    memory_available: int | None = None
    swap: tuple[int, int] | None = None
    network: Counters | None = None
    disks: Counters | None = None
    processes: Mapping[int, ProcessSample] = field(default_factory=dict)


def _attempt(read: Callable[[], _T]) -> _T | None:
    """Une source illisible ou au format inattendu ne prive pas des autres."""
    try:
        return read()
    except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError):
        return None


def _command(*argv: str) -> str:
    return subprocess.run(
        argv, capture_output=True, text=True, errors="replace", check=False,
        timeout=_COMMAND_TIMEOUT_SECONDS, stdin=subprocess.DEVNULL,
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL": "C"},
    ).stdout


def _physical(counters: Counters, sysfs: Path) -> Counters:
    """
    Ne garde que le matériel réel. Un pont, une paire veth, une partition ou un
    volume LVM recompterait les mêmes octets que la carte ou le disque dessous.
    """
    real = {name: value for name, value in counters.items() if (sysfs / name / "device").exists()}
    return real or counters


def _read_linux(pids: Iterable[int], root: Path) -> RawHost:
    proc, sysfs = root / "proc", root / "sys"

    def process(pid: int) -> ProcessSample | None:
        return parse_pid_stat(
            (proc / str(pid) / "stat").read_text(errors="replace"),
            os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE"),
        )

    def disks() -> Counters:
        counters = parse_diskstats((proc / "diskstats").read_text())
        return _physical(counters, sysfs / "block")

    def network() -> Counters:
        counters = parse_net_dev((proc / "net" / "dev").read_text())
        return _physical(counters, sysfs / "class" / "net")

    memory = _attempt(lambda: parse_meminfo((proc / "meminfo").read_text())) or {}
    swap = None
    if "SwapTotal" in memory and "SwapFree" in memory:
        swap = memory["SwapTotal"], memory["SwapTotal"] - memory["SwapFree"]
    samples = {pid: _attempt(lambda pid=pid: process(pid)) for pid in pids}
    return RawHost(
        cpu=_attempt(lambda: parse_proc_stat((proc / "stat").read_text())),
        memory_total=memory.get("MemTotal"),
        memory_available=memory.get("MemAvailable"),
        swap=swap,
        network=_attempt(network),
        disks=_attempt(disks),
        processes={pid: sample for pid, sample in samples.items() if sample},
    )


_mach: tuple[Any, int] | None = None
_mach_lock = threading.Lock()


def _mach_cpu_ticks() -> tuple[int, int] | None:
    """Ticks CPU de macOS (`host_statistics`) : aucune commande ne les cumule."""
    global _mach
    if _mach is None:
        with _mach_lock:
            if _mach is None:
                lib = ctypes.CDLL(None)
                lib.mach_host_self.restype = ctypes.c_uint
                # Une seule fois : chaque appel prend une référence sur le port.
                _mach = lib, lib.mach_host_self()
    lib, host = _mach
    ticks = (ctypes.c_uint * 4)()  # user, system, idle, nice
    count = ctypes.c_uint(4)
    if lib.host_statistics(ctypes.c_uint(host), 3, ticks, ctypes.byref(count)) != 0:
        return None
    return ticks[0] + ticks[1] + ticks[3], sum(ticks)


def _read_macos(pids: Iterable[int]) -> RawHost:
    wanted = ",".join(str(pid) for pid in pids)
    return RawHost(
        cpu=_attempt(_mach_cpu_ticks),
        memory_total=_attempt(lambda: int(_command("sysctl", "-n", "hw.memsize"))),
        memory_available=_attempt(lambda: parse_vm_stat(_command("vm_stat"))),
        swap=_attempt(lambda: parse_swapusage(_command("sysctl", "vm.swapusage"))),
        network=_attempt(lambda: parse_netstat(_command("netstat", "-ibn"))),
        disks=_attempt(lambda: parse_ioreg(
            _command("ioreg", "-c", "IOBlockStorageDriver", "-r", "-w0")
        )),
        processes=(_attempt(lambda: parse_ps(
            _command("ps", "-o", "pid=,rss=,time=,lstart=", "-p", wanted)
        )) if wanted else None) or {},
    )


def read_host(pids: Iterable[int], root: Path = Path("/")) -> RawHost:
    if sys.platform == "darwin":
        return _read_macos(pids)
    if sys.platform.startswith("linux"):
        return _read_linux(pids, root)
    return RawHost()


# ── Débits entre deux relevés ─────────────────────────────────────────────────

def _rates(
    before: Counters | None, after: Counters | None, seconds: float
) -> tuple[float | None, float | None]:
    """
    Octets/s, sur les périphériques présents aux deux relevés : un disque
    branché entre-temps n'apporte pas d'un coup tout son historique.
    """
    if not before or not after or seconds <= 0:
        return None, None
    totals = [0, 0]
    for name in before.keys() & after.keys():
        deltas = [new - old for new, old in zip(after[name], before[name], strict=True)]
        if min(deltas) >= 0:  # compteur reparti de zéro : ignoré pour ce relevé
            totals = [total + delta for total, delta in zip(totals, deltas, strict=True)]
    return round(totals[0] / seconds, 1), round(totals[1] / seconds, 1)


class HostProbe:
    """Transforme deux lectures successives en pourcentages et débits."""

    def __init__(
        self,
        read: Callable[[Iterable[int]], RawHost] = read_host,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._clock = clock
        self._previous: tuple[float, RawHost] | None = None

    def sample(self, pids: Iterable[int]) -> dict[str, Any]:
        """`{"host": {...}, "processes": {pid: {rss_bytes, cpu_pct}}}`."""
        raw = self._read(tuple(pids))
        now = self._clock()
        before_at, before = self._previous or (now, RawHost())
        elapsed = now - before_at
        self._previous = now, raw

        cpu_pct = None
        if raw.cpu and before.cpu:
            busy, total = raw.cpu[0] - before.cpu[0], raw.cpu[1] - before.cpu[1]
            if total > 0 and busy >= 0:
                cpu_pct = round(min(100.0, 100.0 * busy / total), 1)
        load = _attempt(os.getloadavg) or (None, None, None)
        received, sent = _rates(before.network, raw.network, elapsed)
        read, written = _rates(before.disks, raw.disks, elapsed)

        processes: dict[int, dict[str, float | None]] = {}
        for pid, sample in raw.processes.items():
            old = before.processes.get(pid)
            share = None
            if old and old.identity == sample.identity and elapsed > 0:
                # 100 = un cœur entier, comme `top`.
                share = round(max(0.0, 100.0 * (sample.cpu_seconds - old.cpu_seconds) / elapsed), 1)
            processes[pid] = {"rss_bytes": sample.rss_bytes, "cpu_pct": share}

        return {
            "host": {
                "cpu_pct": cpu_pct,
                "cores": os.cpu_count(),
                "load_1m": load[0],
                "load_5m": load[1],
                "load_15m": load[2],
                "memory_total_bytes": raw.memory_total,
                "memory_available_bytes": raw.memory_available,
                "swap_total_bytes": raw.swap[0] if raw.swap else None,
                "swap_used_bytes": raw.swap[1] if raw.swap else None,
                "network_rx_bps": received,
                "network_tx_bps": sent,
                "disk_read_bps": read,
                "disk_write_bps": written,
            },
            "processes": processes,
        }


def disk_usage(roles: Iterable[tuple[str, Path]]) -> list[dict[str, Any]]:
    """
    Espace par rôle, jamais le chemin. Les répertoires de modèles d'un même
    système de fichiers ne comptent qu'une fois ; un chemin absent est omis.
    """
    result: list[dict[str, Any]] = []
    model_devices: set[int] = set()
    for role, path in roles:
        try:
            device = os.stat(path).st_dev
            if role == "models":
                if device in model_devices:
                    continue
                model_devices.add(device)
                if len(model_devices) > 1:
                    role = f"models-{len(model_devices)}"
            usage = shutil.disk_usage(path)
        except OSError:
            continue
        result.append({"role": role, "total_bytes": usage.total, "free_bytes": usage.free})
    return result


def process_name(pid: int) -> str | None:
    """Nom court d'un processus que le pilote GPU n'a pas su nommer (Linux)."""
    name = _attempt(lambda: Path(f"/proc/{pid}/comm").read_text(errors="replace").strip())
    return name[:64] if name else None


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and os.uname().machine == "arm64"
