"""
Sonde GPU de télémétrie : charge, température, puissance, horloges, bridages
et processus, lus par `nvidia-smi`.

Distincte de `gpu_inventory`, qui gouverne l'admission et refuse une mesure
incomplète. Ici chaque champ est indépendant : « [N/A] » donne None pour ce
champ seul. C'est la situation normale d'une DGX Spark (GB10), dont le pilote ne
publie ni mémoire, ni limite de puissance, ni ventilateur.

`nvidia-smi` refuse TOUTE la requête dès qu'un champ lui est inconnu, et les
noms changent d'une génération de pilote à l'autre
(`clocks_throttle_reasons.active` → `clocks_event_reasons.active`). Le champ
refusé est donc remplacé par son ancien nom ou retiré, et ce choix est mémorisé.

Partagé avec le node-agent : aucun import de configuration.
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from aio_compat import wait_for
from gpu_inventory import (
    MAX_GPU_DEVICES,
    MAX_NVIDIA_OUTPUT_BYTES,
    NVIDIA_SMI_FORMAT,
    SCOPE_MIG_UNSUPPORTED,
    SCOPE_OK,
    assess_visible_scope,
    nvidia_smi_environment,
)
from host_telemetry import process_name

log = logging.getLogger(__name__)
_KILL_WAIT_TIMEOUT_SECONDS = 2.0

UNAVAILABLE = "nvidia_smi_unavailable"
TIMEOUT = "nvidia_smi_timeout"
FAILED = "nvidia_smi_failed"
PARSE_ERROR = "nvidia_smi_parse_error"

# Champ de sortie → noms nvidia-smi, du plus récent au plus ancien.
_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("index", ("index",)),
    ("uuid", ("uuid",)),
    ("name", ("name",)),
    ("utilization_pct", ("utilization.gpu",)),
    ("memory_utilization_pct", ("utilization.memory",)),
    ("temperature_c", ("temperature.gpu",)),
    ("temperature_margin_c", ("temperature.gpu.tlimit",)),
    ("power_w", ("power.draw",)),
    ("power_limit_w", ("power.limit",)),
    ("clock_sm_mhz", ("clocks.current.sm", "clocks.sm")),
    ("clock_sm_max_mhz", ("clocks.max.sm",)),
    ("clock_mem_mhz", ("clocks.current.memory", "clocks.mem")),
    ("fan_pct", ("fan.speed",)),
    ("pstate", ("pstate",)),
    ("reasons", ("clocks_event_reasons.active", "clocks_throttle_reasons.active")),
    ("memory_used_mb", ("memory.used",)),
    ("memory_total_mb", ("memory.total",)),
    ("pcie_gen", ("pcie.link.gen.gpucurrent", "pcie.link.gen.current")),
    ("pcie_width", ("pcie.link.width.current",)),
    ("ecc_uncorrected", ("ecc.errors.uncorrected.volatile.total",)),
    ("mig_mode_current", ("mig.mode.current",)),
)
_REQUIRED = frozenset({"index", "uuid", "name"})
_APPS_QUERY = "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory"

# La phrase sort sur stdout ou stderr, avec un code de retour qui varie selon
# les versions : seul le texte fait foi.
_REFUSED_FIELD = re.compile(r'"?([\w.]+)"?\s+is not a valid field to query', re.IGNORECASE)

# Masque NVML des raisons d'horloge. Repos (0x1), réglages d'horloge
# applicatifs (0x2) et d'affichage (0x100) sont des choix, pas des bridages.
_POWER_CAP = 0x04
_HW_SLOWDOWN = 0x08
_SYNC_BOOST = 0x10
_SW_THERMAL = 0x20
_HW_THERMAL = 0x40
_POWER_BRAKE = 0x80

MAX_PROCESSES = 64
# Sans nvidia-smi (Mac, orchestrateur sans GPU), inutile de relancer un exec à
# chaque relevé ; un pilote en panne est réessayé de moins en moins souvent.
MISSING_RETRY_SECONDS = 300.0
FAILURE_BACKOFF_MAX_SECONDS = 60.0


class GpuProbeError(Exception):
    """Sonde inexploitable ; `code` est stable et sans détail d'hôte."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _number(raw: str) -> float | None:
    """« [N/A] », « [Not Supported] », vide ou non fini → None."""
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _positive(raw: str) -> float | None:
    value = _number(raw)
    return value if value is not None and value >= 0 else None


def _integer(raw: str) -> int | None:
    value = _positive(raw)
    return int(value) if value is not None else None


def decode_throttle_reasons(raw: str, utilization_pct: float | None) -> list[str]:
    """
    Masque hexadécimal → codes stables, sans doublon.

    `hw_slowdown` accompagne toujours sa cause (thermique ou frein
    d'alimentation) quand le pilote la connaît : il n'est rapporté que seul. Un
    GPU sans aucun travail n'est pas limité par sa puissance : le GB10 au repos
    lève pourtant ce bit en permanence, à 4 W.
    """
    try:
        mask = int(raw.strip(), 0)
    except ValueError:
        return []
    reasons: list[str] = []
    if mask & (_SW_THERMAL | _HW_THERMAL):
        reasons.append("thermal")
    if mask & _POWER_CAP and utilization_pct != 0:
        reasons.append("power_cap")
    if mask & _POWER_BRAKE:
        reasons.append("power_brake")
    if mask & _HW_SLOWDOWN and not mask & (_HW_THERMAL | _POWER_BRAKE):
        reasons.append("hw_slowdown")
    if mask & _SYNC_BOOST:
        reasons.append("sync_boost")
    return reasons


def parse_gpu_rows(text: str, columns: list[str]) -> tuple[list[dict[str, Any]], int]:
    """Lignes CSV → GPU, et nombre de lignes malformées (sautées, jamais devinées)."""
    gpus: list[dict[str, Any]] = []
    malformed = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != len(columns) or len(gpus) >= MAX_GPU_DEVICES:
            malformed += 1
            continue
        row = dict(zip(columns, cells, strict=True))
        uuid = row.get("uuid", "")
        if not uuid or uuid.startswith("["):
            malformed += 1
            continue

        def cell(name: str, row: dict[str, str] = row) -> str:
            return row.get(name, "")

        utilization = _positive(cell("utilization_pct"))
        temperature = _number(cell("temperature_c"))
        # `tlimit` est la marge restante avant la température maximale de
        # fonctionnement : la limite absolue s'en déduit.
        margin = _number(cell("temperature_margin_c"))
        pstate = cell("pstate")
        mig_raw = cell("mig_mode_current")
        gpus.append({
            "index": _integer(cell("index")),
            "uuid": uuid[:160],
            "name": cell("name")[:160],
            "visible": True,
            "mig_mode_current": "" if not mig_raw or mig_raw.startswith("[") else mig_raw,
            "utilization_pct": utilization,
            "memory_utilization_pct": _positive(cell("memory_utilization_pct")),
            "temperature_c": temperature,
            "temperature_limit_c": (
                temperature + margin if temperature is not None and margin is not None else None
            ),
            "power_w": _positive(cell("power_w")),
            "power_limit_w": _positive(cell("power_limit_w")),
            "clock_sm_mhz": _positive(cell("clock_sm_mhz")),
            "clock_sm_max_mhz": _positive(cell("clock_sm_max_mhz")),
            "clock_mem_mhz": _positive(cell("clock_mem_mhz")),
            "fan_pct": _positive(cell("fan_pct")),
            "pstate": pstate if re.fullmatch(r"P\d{1,2}", pstate) else None,
            "throttle_reasons": decode_throttle_reasons(cell("reasons"), utilization),
            "memory_used_mb": _positive(cell("memory_used_mb")),
            "memory_total_mb": _positive(cell("memory_total_mb")),
            "pcie_gen": _integer(cell("pcie_gen")),
            "pcie_width": _integer(cell("pcie_width")),
            "ecc_uncorrected": _integer(cell("ecc_uncorrected")),
            "processes": [],
        })
    return gpus, malformed


def short_process_name(raw: str) -> str | None:
    """Nom du binaire seul : ni chemin, ni arguments. None si le pilote l'ignore."""
    raw = raw.strip()
    if not raw or raw.startswith("["):  # « [Not Found] », « [Insufficient Permissions] »
        return None
    return raw.split()[0].rsplit("/", 1)[-1][:64] or None


def parse_compute_apps(text: str) -> dict[str, list[dict[str, Any]]]:
    """Processus de calcul par UUID de GPU ; `name` vaut None s'il est inconnu."""
    result: dict[str, list[dict[str, Any]]] = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        # Le nom peut contenir une virgule : il occupe tout le milieu.
        if len(cells) < 4 or not cells[1].isdigit():
            continue
        processes = result.setdefault(cells[0], [])
        if len(processes) < MAX_PROCESSES:
            processes.append({
                "pid": int(cells[1]),
                "name": short_process_name(",".join(cells[2:-1])),
                "memory_mb": _positive(cells[-1]),
            })
    return result


@dataclass(frozen=True)
class _Identity:
    index: int | None
    uuid: str
    mig_mode_current: str = ""


def mark_visible(gpus: list[dict[str, Any]], cuda_visible_devices: str | None) -> str:
    """
    Pose `visible` avec l'unique verdict de périmètre du dépôt (`gpu_inventory`).

    Un périmètre invalide, vide ou MIG non pris en charge ne laisse aucun GPU
    visible : les workloads voisins restent hors de la télémétrie.
    """
    devices = [
        _Identity(gpu["index"], gpu["uuid"], str(gpu.get("mig_mode_current") or ""))
        for gpu in gpus
    ]
    scope = assess_visible_scope(devices, cuda_visible_devices)
    has_mig_uuid = any(gpu["uuid"].upper().startswith("MIG-") for gpu in gpus)
    reason = (
        SCOPE_MIG_UNSUPPORTED
        if has_mig_uuid and scope.reason == SCOPE_OK
        else scope.reason
    )
    visible = {device.uuid for device in scope.devices} if reason == SCOPE_OK else set()
    for gpu in gpus:
        gpu["visible"] = gpu["uuid"] in visible
    return reason


def _resolve_process_names(pids: Iterable[int]) -> dict[int, str | None]:
    """Résout hors boucle asyncio les noms manquants via `/proc/<pid>/comm`."""
    return {pid: process_name(pid) for pid in dict.fromkeys(pids)}


async def _kill(process: asyncio.subprocess.Process) -> None:
    try:
        process.kill()
    except (OSError, ProcessLookupError):
        pass
    try:
        await wait_for(process.wait(), _KILL_WAIT_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        log.warning("nvidia-smi n'a pas quitté après SIGKILL (état D possible).")
    except (Exception, asyncio.CancelledError):
        pass


async def _run_nvidia_smi(
    query: str, timeout: float, env: Mapping[str, str]
) -> tuple[int, str, str]:
    """(code de retour, stdout, stderr), sans jamais laisser d'orphelin."""
    try:
        process = await asyncio.create_subprocess_exec(
            "nvidia-smi", query, NVIDIA_SMI_FORMAT,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=nvidia_smi_environment(env),
        )
    except OSError as exc:
        raise GpuProbeError(UNAVAILABLE) from exc
    try:
        stdout, stderr = await wait_for(process.communicate(), timeout)
    except asyncio.TimeoutError:
        await _kill(process)
        raise GpuProbeError(TIMEOUT) from None
    except asyncio.CancelledError:
        await _kill(process)
        raise
    if len(stdout) > MAX_NVIDIA_OUTPUT_BYTES:
        raise GpuProbeError("nvidia_smi_output_too_large")
    return (
        process.returncode or 0,
        stdout.decode("utf-8", errors="replace"),
        stderr[:4096].decode("utf-8", errors="replace"),
    )


@dataclass
class GpuTelemetryProbe:
    """Sonde réutilisable : retient les champs refusés et espace les échecs."""

    cuda_visible_devices: str | None = None
    timeout: float = 5.0
    env: Mapping[str, str] | None = None
    clock: Callable[[], float] = time.monotonic
    # Nom courant de chaque champ ; un champ absent n'est plus demandé.
    _names: dict[str, str] = field(
        default_factory=lambda: {key: names[0] for key, names in _FIELDS}
    )
    _next_attempt: float = 0.0
    _failures: int = 0
    _last_error: str | None = None
    _last: list[dict[str, Any]] = field(default_factory=list)

    async def sample(self) -> list[dict[str, Any]]:
        """GPU mesurés. Lève `GpuProbeError` ; en repli, l'erreur précédente."""
        if self.clock() < self._next_attempt:
            if self._last_error:
                raise GpuProbeError(self._last_error)
            return self._last
        started = self.clock()
        try:
            gpus = await self._probe()
        except GpuProbeError as exc:
            self._failures += 1
            self._last_error = exc.code
            self._next_attempt = self.clock() + (
                MISSING_RETRY_SECONDS if exc.code == UNAVAILABLE
                else min(FAILURE_BACKOFF_MAX_SECONDS, 5.0 * 2 ** min(self._failures - 1, 6))
            )
            raise
        self._failures = 0
        self._last_error = None
        self._last = gpus
        # Pilote sans mode persistance : chaque appel le réinitialise et prend
        # plusieurs secondes. Le relevé sert alors un peu plus longtemps.
        now = self.clock()
        self._next_attempt = now + min(20.0, 4 * (now - started)) if now - started > 1.0 else now
        return gpus

    async def _probe(self) -> list[dict[str, Any]]:
        env = self.env if self.env is not None else os.environ
        raw_scope = (
            self.cuda_visible_devices
            if self.cuda_visible_devices is not None
            else env.get("CUDA_VISIBLE_DEVICES")
        )
        text = await self._query_gpus(env)
        gpus, malformed = parse_gpu_rows(text, list(self._names))
        if not gpus:
            raise GpuProbeError(PARSE_ERROR if malformed else "gpu_inventory_empty")
        mark_visible(gpus, raw_scope)
        for gpu in gpus:
            gpu.pop("mig_mode_current", None)
        visible_gpus = [gpu for gpu in gpus if gpu["visible"]]
        if not visible_gpus:
            return gpus
        try:
            code, stdout, _ = await _run_nvidia_smi(_APPS_QUERY, self.timeout, env)
        except GpuProbeError:
            return gpus  # la liste des processus est un complément
        if code == 0:
            processes = parse_compute_apps(stdout)
            missing: list[dict[str, Any]] = []
            for gpu in visible_gpus:
                gpu["processes"] = processes.get(gpu["uuid"], [])
                missing.extend(proc for proc in gpu["processes"] if proc["name"] is None)
            if missing:
                names = await asyncio.to_thread(
                    _resolve_process_names, [proc["pid"] for proc in missing]
                )
                for proc in missing:
                    proc["name"] = names.get(proc["pid"])
        return gpus

    async def _query_gpus(self, env: Mapping[str, str]) -> str:
        # Chaque tour retire ou remplace au moins un champ : la boucle est bornée.
        while True:
            query = "--query-gpu=" + ",".join(self._names.values())
            code, stdout, stderr = await _run_nvidia_smi(query, self.timeout, env)
            refused = set(_REFUSED_FIELD.findall(f"{stdout}\n{stderr}"))
            if refused:
                if not self._drop(refused):
                    raise GpuProbeError(FAILED)
                continue
            if code != 0:
                raise GpuProbeError(FAILED)
            return stdout

    def _drop(self, refused: set[str]) -> bool:
        """Passe au nom suivant de chaque champ refusé, ou l'abandonne."""
        changed = False
        for key, candidates in _FIELDS:
            current = self._names.get(key)
            if current not in refused:
                continue
            following = candidates[candidates.index(current) + 1:]
            if following:
                self._names[key] = following[0]
            elif key in _REQUIRED:
                return False
            else:
                del self._names[key]
            changed = True
        return changed
