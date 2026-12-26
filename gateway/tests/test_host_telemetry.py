"""Sonde hôte : analyse de captures Linux et macOS, puis lecture réelle."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

import host_telemetry as host
from host_telemetry import HostProbe, ProcessSample, RawHost

_STAT = """\
cpu  1000 50 300 8000 200 10 40 0 500 0
cpu0 500 25 150 4000 100 5 20 0 250 0
intr 1
"""
_MEMINFO = """\
MemTotal:       125513216 kB
MemFree:         2048000 kB
MemAvailable:   60000000 kB
SwapTotal:      16777212 kB
SwapFree:       16000000 kB
HugePages_Total:       0
"""
_NET = """\
Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes packets errs drop fifo colls carrier compressed
    lo: 999999   10    0    0    0     0          0         0   999999   10    0    0    0     0       0          0
enP7s7: 5000     50    0    0    0     0          0         0     7000   60    0    0    0     0       0          0
docker0: 4000    40    0    0    0     0          0         0     3000   30    0    0    0     0       0          0
"""
_DISKS = """\
 259       0 nvme0n1 1000 0 2048 10 500 0 4096 20 0 0 0 0 0 0 0 0 0
 259       1 nvme0n1p1 900 0 2000 10 400 0 4000 20 0 0 0 0 0 0 0 0 0
 253       0 dm-0 900 0 2000 10 400 0 4000 20 0 0 0 0 0 0 0 0 0
"""
_PID = "4242 (llama server) (x)) S 1 1 1 0 -1 4194304 1 0 0 0 900 100 0 0 20 0 8 0 555 1000 2000 18446744073709551615"


@pytest.fixture
def linux_root(tmp_path: Path) -> Path:
    files = {
        "proc/stat": _STAT, "proc/meminfo": _MEMINFO, "proc/net/dev": _NET,
        "proc/diskstats": _DISKS, "proc/4242/stat": _PID,
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for device in ("sys/class/net/enP7s7/device", "sys/block/nvme0n1/device"):
        (tmp_path / device).mkdir(parents=True)
    return tmp_path


def test_linux_lit_tout_et_ignore_le_materiel_virtuel(linux_root: Path) -> None:
    raw = host._read_linux([4242, 99999], linux_root)
    assert raw.cpu == (1400, 9600)  # iowait = repos, guest déjà dans user
    assert raw.memory_total == 125513216 * 1024
    assert raw.memory_available == 60000000 * 1024
    assert raw.swap == (16777212 * 1024, 777212 * 1024)
    # Le trafic de docker0 passe aussi par la carte, dm-0 par le disque.
    assert raw.network == {"enP7s7": (5000, 7000)}
    assert raw.disks == {"nvme0n1": (2048 * 512, 4096 * 512)}
    assert set(raw.processes) == {4242}
    sample = raw.processes[4242]
    assert sample.identity == "555"
    assert sample.cpu_seconds == 1000 / os.sysconf("SC_CLK_TCK")
    assert sample.rss_bytes == 2000 * os.sysconf("SC_PAGE_SIZE")


def test_source_illisible_ne_prive_pas_des_autres(linux_root: Path) -> None:
    (linux_root / "proc/stat").write_text("cpu a b c d\n")
    (linux_root / "proc/diskstats").unlink()
    raw = host._read_linux([], linux_root)
    assert raw.cpu is None and raw.disks is None
    assert raw.memory_total and raw.network


def test_parse_net_dev_ignore_champ_emis_non_numerique() -> None:
    sample = (
        "bad0: 100 1 0 0 0 0 0 0 non_numerique 2 0 0 0 0 0 0\n"
        "eth0: 500 5 0 0 0 0 0 0 900 9 0 0 0 0 0 0\n"
    )
    assert host.parse_net_dev(sample) == {"eth0": (500, 900)}


def test_debits_entre_deux_releves() -> None:
    now = [0.0]
    reads = [
        RawHost(
            cpu=(100, 1000), network={"a": (0, 0), "b": (10, 10)}, disks={"d": (100, 100)},
            processes={1: ProcessSample("x", 5.0, 10), 2: ProcessSample("old", 90.0, 10)},
        ),
        RawHost(
            cpu=(350, 2000), network={"a": (1000, 500), "c": (10**12, 0)}, disks={"d": (50, 300)},
            processes={1: ProcessSample("x", 20.0, 20), 2: ProcessSample("new", 1.0, 10)},
        ),
    ]
    probe = HostProbe(read=lambda _pids: reads.pop(0), clock=lambda: now[0])

    first = probe.sample([1])
    assert first["host"]["cpu_pct"] is None and first["host"]["network_rx_bps"] is None

    now[0] = 10.0
    second = probe.sample([1])
    assert second["host"]["cpu_pct"] == 25.0
    # L'interface apparue entre-temps n'apporte pas son historique.
    assert (second["host"]["network_rx_bps"], second["host"]["network_tx_bps"]) == (100, 50)
    assert second["host"]["disk_read_bps"] == 0  # compteur reparti de zéro
    assert second["processes"][1] == {"rss_bytes": 20, "cpu_pct": 150.0}
    assert second["processes"][2]["cpu_pct"] is None  # même PID, autre processus


def test_analyses_macos() -> None:
    assert host.parse_vm_stat(
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                   18372.\n"
        "Pages inactive:                              583474.\n"
        '"Translation faults":                     325576994.\n'
    ) == (18372 + 583474) * 16384
    assert host.parse_swapusage(
        "vm.swapusage: total = 2048,00M  used = 393,12M  free = 1654,88M  (encrypted)"
    ) == (2048 * 1024 ** 2, int(393.12 * 1024 ** 2))
    assert host.parse_netstat(
        "Name Mtu Network Address Ipkts Ierrs Ibytes Opkts Oerrs Obytes Coll\n"
        "lo0 16384 <Link#1> 916313 0 3012141431 916313 0 3012141431 0\n"
        "gif0* 1280 <Link#2> 1 0 7 2 0 8 0\n"
        "en0 1500 <Link#15> fc:b2:14:bd:ef:6e 27853642 0 40424035544 2269575 0 1193537435 0\n"
        "en0 1500 fe80::811:8 fe80:f::811:84aa: 27853642 - 40424035544 2269575 - 1193537435 -\n"
    ) == {"gif0*": (7, 8), "en0": (40424035544, 1193537435)}
    assert host.parse_ps("  42   3264   1:02:03.50 Sat Dec 26 02:08:32 2026\nbruit\n") == {
        42: ProcessSample("Sat Dec 26 02:08:32 2026", 3723.5, 3264 * 1024)
    }


def test_espace_disque_par_role_sans_chemin(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    disks = host.disk_usage([
        ("models", tmp_path / "a"), ("models", tmp_path / "b"),
        ("models", tmp_path / "absent"), ("database", tmp_path),
    ])
    # Deux répertoires d'un même disque ne sont pas deux disques.
    assert [disk["role"] for disk in disks] == ["models", "database"]
    assert all(disk["total_bytes"] > disk["free_bytes"] > 0 for disk in disks)
    assert str(tmp_path) not in repr(disks)


@pytest.mark.skipif(
    sys.platform != "darwin" and not sys.platform.startswith("linux"),
    reason="plateforme sans sonde",
)
def test_cette_machine_rend_des_valeurs_plausibles() -> None:
    probe = HostProbe()
    probe.sample([os.getpid()])
    end = os.times().user + 0.2
    while os.times().user < end:  # assez de travail pour un pourcentage lisible
        pass
    sample = probe.sample([os.getpid()])
    machine, process = sample["host"], sample["processes"][os.getpid()]
    assert 0 <= machine["cpu_pct"] <= 100
    assert machine["cores"] == os.cpu_count()
    assert 2 ** 30 < machine["memory_total_bytes"] < 2 ** 50
    assert 0 < machine["memory_available_bytes"] < machine["memory_total_bytes"]
    assert 0 <= machine["swap_used_bytes"] <= machine["swap_total_bytes"]
    assert machine["load_1m"] >= 0
    assert 2 ** 20 < process["rss_bytes"] < machine["memory_total_bytes"]
    assert process["cpu_pct"] > 20
