"""Sonde GPU de télémétrie : captures réelles, champs refusés, pannes isolées."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

import gpu_telemetry
from gpu_telemetry import GpuProbeError, GpuTelemetryProbe

_COLUMNS = [key for key, _ in gpu_telemetry._FIELDS]

# GB10 : valeurs relevées en charge (pilote 595.91.07) et au repos (580.173.02),
# captures publiques du projet nvidia_gpu_exporter. H100 : champs disponibles
# d'après la capture 580.196.07 du même projet, valeurs de charge composées.
_H100 = (
    "0, GPU-h100, NVIDIA H100 80GB HBM3, 97, 61, 71, 16, 688.12, 700.00, 1755, 1980, 2619, "
    "[N/A], P0, 0x0000000000000004, 61440, 81559, 5, 16, 0, Disabled"
)
_GB10_LOAD = (
    "0, GPU-gb10, NVIDIA GB10, 4, 0, 46, 51, 17.97, [N/A], 2561, 3003, [N/A], "
    "[N/A], P0, 0x0000000000000000, [N/A], [N/A], 1, 1, [N/A], [N/A]"
)
_GB10_IDLE = (
    "0, GPU-gb10, NVIDIA GB10, 0, 0, 36, 60, 3.86, [N/A], 208, 3003, [N/A], "
    "[N/A], P8, 0x0000000000000004, [N/A], [N/A], 1, 1, [N/A], [N/A]"
)

_RTX_WITHOUT_TLIMIT = (
    "0, GPU-old, NVIDIA GeForce RTX 2080 SUPER, 8, 3, 39, 96.39, 250.00, 2070, 2145, 7500, "
    "37, P2, 0x0000000000000020, 586, 7982, 3, 16, [N/A], [N/A]"
)


def _parse(*lines: str) -> tuple[list[dict], int]:
    return gpu_telemetry.parse_gpu_rows("\n".join(lines), _COLUMNS)


def test_carte_datacenter_complete() -> None:
    (gpu,), malformed = _parse(_H100)
    assert malformed == 0
    assert gpu["utilization_pct"] == 97
    # Marge de 16 °C à 71 °C : la limite est absolue dans le contrat.
    assert (gpu["temperature_c"], gpu["temperature_limit_c"]) == (71, 87)
    assert (gpu["power_w"], gpu["power_limit_w"]) == (688.12, 700)
    assert (gpu["memory_used_mb"], gpu["memory_total_mb"]) == (61440, 81559)
    assert gpu["throttle_reasons"] == ["power_cap"]
    assert gpu["fan_pct"] is None  # refroidissement passif
    assert gpu["ecc_uncorrected"] == 0


def test_gb10_chaque_na_ne_prive_que_son_champ() -> None:
    (gpu,), malformed = _parse(_GB10_LOAD)
    assert malformed == 0
    missing = {key for key, value in gpu.items() if value is None}
    assert missing == {
        "power_limit_w", "clock_mem_mhz", "fan_pct", "memory_used_mb",
        "memory_total_mb", "ecc_uncorrected",
    }
    assert gpu["temperature_limit_c"] == 97
    assert gpu["clock_sm_mhz"] == 2561


def test_gb10_au_repos_n_est_pas_bride_par_sa_puissance() -> None:
    (gpu,), _ = _parse(_GB10_IDLE)
    assert gpu["throttle_reasons"] == []
    # Contrôle positif : le même bit compte dès que le GPU travaille.
    assert gpu_telemetry.decode_throttle_reasons("0x4", 50) == ["power_cap"]


@pytest.mark.parametrize(("mask", "expected"), [
    ("0x0000000000000001", []),  # repos
    ("0x0000000000000102", []),  # horloges applicatives et d'affichage : un choix
    ("0x0000000000000020", ["thermal"]),
    ("0x0000000000000048", ["thermal"]),  # la cause efface hw_slowdown
    ("0x0000000000000008", ["hw_slowdown"]),
    ("0x0000000000000088", ["power_brake"]),
    ("0x0000000000000010", ["sync_boost"]),
    ("[N/A]", []),
])
def test_raisons_de_bridage(mask: str, expected: list[str]) -> None:
    assert gpu_telemetry.decode_throttle_reasons(mask, 90) == expected


def test_ligne_malformee_sautee_sans_perdre_les_autres() -> None:
    gpus, malformed = _parse("0, GPU-x, tronquée", _H100, "")
    assert [gpu["uuid"] for gpu in gpus] == ["GPU-h100"]
    assert malformed == 1


def test_processus_nom_court_sans_chemin_ni_argument() -> None:
    apps = gpu_telemetry.parse_compute_apps(
        "GPU-gb10, 12256, /opt/llama.cpp/current/llama-server, 24859\n"
        "GPU-gb10, 250809, [Not Found], 385\n"
        "GPU-gb10, 42, /usr/bin/python3 /home/alice/secret,v2.py, [N/A]\n"
        "bruit\n"
    )
    assert apps == {"GPU-gb10": [
        {"pid": 12256, "name": "llama-server", "memory_mb": 24859},
        {"pid": 250809, "name": None, "memory_mb": 385},
        {"pid": 42, "name": "python3", "memory_mb": None},
    ]}


# ── Vrai sous-processus, faux nvidia-smi ──────────────────────────────────────

def _install(tmp_path: Path, body: str) -> dict[str, str]:
    script = tmp_path / "nvidia-smi"
    script.write_text(f"#!/bin/sh\necho \"$1\" >> '{tmp_path}/calls'\n{body}\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return {"PATH": f"{tmp_path}{os.pathsep}/usr/bin{os.pathsep}/bin"}


def _calls(tmp_path: Path) -> list[str]:
    path = tmp_path / "calls"
    return path.read_text().splitlines() if path.exists() else []


@pytest.mark.anyio
@pytest.mark.parametrize("exit_code", [0, 2])
async def test_champ_refuse_remplace_puis_memorise(tmp_path: Path, exit_code: int) -> None:
    """Un pilote ancien ignore deux champs ; le code de retour varie selon les versions."""
    env = _install(tmp_path, f"""
case "$1" in
  *clocks_event_reasons.active*)
    echo 'Field "clocks_event_reasons.active" is not a valid field to query.'; exit {exit_code};;
  *temperature.gpu.tlimit*)
    echo 'Field "temperature.gpu.tlimit" is not a valid field to query.'; exit {exit_code};;
  *compute-apps*) echo 'GPU-old, 41481, ffmpeg, 219';;
  *) echo '{_RTX_WITHOUT_TLIMIT}';;
esac""")
    probe = GpuTelemetryProbe(env=env)

    (gpu,) = await probe.sample()
    assert gpu["temperature_c"] == 39
    assert gpu["temperature_limit_c"] is None
    assert gpu["throttle_reasons"] == ["thermal"]  # lu sous l'ancien nom
    assert gpu["fan_pct"] == 37
    assert gpu["processes"][0]["pid"] == 41481
    first = len(_calls(tmp_path))
    assert first == 4  # deux refus, une réussite, la liste des processus

    await probe.sample()
    later = _calls(tmp_path)[first:]
    assert len(later) == 2
    assert "clocks_throttle_reasons.active" in later[0] and "tlimit" not in later[0]


@pytest.mark.anyio
async def test_perimetre_cuda_applique(tmp_path: Path) -> None:
    env = _install(tmp_path, f"""
case "$1" in *compute-apps*) exit 1;; esac
echo '{_H100}'
echo '{_H100.replace("0, GPU-h100", "1, GPU-autre", 1)}'""")
    gpus = await GpuTelemetryProbe(cuda_visible_devices="1", env=env).sample()
    assert [(gpu["uuid"], gpu["visible"]) for gpu in gpus] == [
        ("GPU-h100", False), ("GPU-autre", True),
    ]
    assert all(gpu["processes"] == [] for gpu in gpus)


@pytest.mark.anyio
async def test_nvidia_smi_absent_n_est_pas_relance_a_chaque_releve(
    tmp_path: Path, monkeypatch
) -> None:
    attempts = 0
    real = gpu_telemetry.asyncio.create_subprocess_exec

    async def counting(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        return await real(*args, **kwargs)

    monkeypatch.setattr(gpu_telemetry.asyncio, "create_subprocess_exec", counting)
    now = [100.0]
    probe = GpuTelemetryProbe(env={"PATH": str(tmp_path)}, clock=lambda: now[0])
    for _ in range(10):
        with pytest.raises(GpuProbeError) as caught:
            await probe.sample()
        assert caught.value.code == "nvidia_smi_unavailable"
        now[0] += 5
    assert attempts == 1

    now[0] += gpu_telemetry.MISSING_RETRY_SECONDS
    with pytest.raises(GpuProbeError):
        await probe.sample()
    assert attempts == 2


@pytest.mark.anyio
async def test_pilote_bloque_rend_un_code_et_tue_le_processus(tmp_path: Path) -> None:
    env = _install(tmp_path, f"echo $$ > '{tmp_path}/pid'\nexec sleep 30")
    with pytest.raises(GpuProbeError) as caught:
        await GpuTelemetryProbe(env=env, timeout=0.5).sample()
    assert caught.value.code == "nvidia_smi_timeout"
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


@pytest.mark.anyio
async def test_env_cuda_visible_devices_et_isolation_processus(
    tmp_path: Path, monkeypatch
) -> None:
    """Repli sur env['CUDA_VISIBLE_DEVICES'] ; processus et /proc ignorés hors périmètre."""
    env = _install(tmp_path, f"""
case "$1" in
  *compute-apps*)
    echo 'GPU-h100, 111, [Not Found], 4000'
    echo 'GPU-autre, 222, [Not Found], 2000'
    exit 0;;
esac
echo '{_H100}'
echo '{_H100.replace("0, GPU-h100", "1, GPU-autre", 1)}'""")
    env["CUDA_VISIBLE_DEVICES"] = "1"
    looked_up: list[int] = []

    def fake_process_name(pid: int) -> str | None:
        looked_up.append(pid)
        return f"proc-{pid}"

    monkeypatch.setattr(gpu_telemetry, "process_name", fake_process_name)
    gpus = await GpuTelemetryProbe(env=env).sample()

    by_uuid = {gpu["uuid"]: gpu for gpu in gpus}
    assert by_uuid["GPU-h100"]["visible"] is False
    assert by_uuid["GPU-h100"]["processes"] == []
    assert by_uuid["GPU-autre"]["visible"] is True
    assert by_uuid["GPU-autre"]["processes"] == [
        {"pid": 222, "name": "proc-222", "memory_mb": 2000.0},
    ]
    assert looked_up == [222]
    assert all("mig_mode_current" not in gpu for gpu in gpus)


@pytest.mark.anyio
@pytest.mark.parametrize("scope", ["0,invalide", "", "-1", "0,MIG-abc"])
async def test_perimetre_invalide_vide_ou_mig_masque_tous_les_gpu(
    tmp_path: Path, scope: str
) -> None:
    env = _install(tmp_path, f"""
case "$1" in *compute-apps*) echo 'GPU-h100, 111, secret, 4000'; exit 0;; esac
echo '{_H100}'
echo '{_H100.replace("0, GPU-h100", "1, GPU-autre", 1)}'""")
    gpus = await GpuTelemetryProbe(cuda_visible_devices=scope, env=env).sample()
    assert len(gpus) == 2
    assert all(gpu["visible"] is False and gpu["processes"] == [] for gpu in gpus)
    # Sans GPU visible, `--query-compute-apps` n'est même pas lancé.
    assert not any("compute-apps" in call for call in _calls(tmp_path))


@pytest.mark.anyio
async def test_gpu_en_mode_mig_actif_est_masque(tmp_path: Path) -> None:
    mig_row = _H100.rsplit(",", 1)[0] + ", Enabled"
    env = _install(tmp_path, f"""
case "$1" in *compute-apps*) echo 'GPU-h100, 111, secret, 4000'; exit 0;; esac
echo '{mig_row}'""")
    (gpu,) = await GpuTelemetryProbe(env=env).sample()
    assert gpu["visible"] is False
    assert gpu["processes"] == []


@pytest.mark.anyio
async def test_kill_borne_sur_processus_bloque_etat_d(monkeypatch, caplog) -> None:
    import asyncio

    killed = False

    class _StuckProcess:
        def kill(self) -> None:
            nonlocal killed
            killed = True

        async def wait(self) -> int:
            await asyncio.Event().wait()
            return 0

    monkeypatch.setattr(gpu_telemetry, "_KILL_WAIT_TIMEOUT_SECONDS", 0.05)
    with caplog.at_level("WARNING", logger="gpu_telemetry"):
        await gpu_telemetry._kill(_StuckProcess())  # type: ignore[arg-type]
    assert killed is True
    assert any("SIGKILL" in record.message for record in caplog.records)
