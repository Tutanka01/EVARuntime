"""
Tests pour cluster/nodes_config.py — parsing et validation de nodes.yaml.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from cluster.nodes_config import (
    ClusterConfig,
    NodeConfig,
    load_nodes_config,
)


def _write(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "nodes.yaml"
    p.write_text(content, encoding="utf-8")
    return p


# ── Cas valides ──────────────────────────────────────────────────────────────

class TestLoadValid:
    def test_minimal_two_nodes(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: dgx-a
    base_url: https://dgx-a.local:9443
  - id: dgx-b
    base_url: https://dgx-b.local:9443
""",
        )
        cfg = load_nodes_config(path)

        assert isinstance(cfg, ClusterConfig)
        assert len(cfg.nodes) == 2
        assert cfg.nodes[0].id == "dgx-a"
        assert cfg.nodes[0].base_url == "https://dgx-a.local:9443"
        assert cfg.tls_verify is True

    def test_description_optional(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: https://x:9443
    description: "Mon premier nœud"
""",
        )
        cfg = load_nodes_config(path)
        assert cfg.nodes[0].description == "Mon premier nœud"

    def test_trailing_slash_stripped(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: https://x:9443/
""",
        )
        cfg = load_nodes_config(path)
        assert cfg.nodes[0].base_url == "https://x:9443"

    def test_get_returns_node_by_id(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: https://a:9443
  - id: b
    base_url: https://b:9443
""",
        )
        cfg = load_nodes_config(path)
        assert cfg.get("b") == NodeConfig(id="b", base_url="https://b:9443")
        assert cfg.get("inconnu") is None


# ── tls_verify ───────────────────────────────────────────────────────────────

class TestTlsVerify:
    def test_default_true(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        assert load_nodes_config(path).tls_verify is True

    def test_explicit_false(self, tmp_path):
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: false
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        assert load_nodes_config(path).tls_verify is False

    def test_string_false_accepted(self, tmp_path):
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: "false"
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        assert load_nodes_config(path).tls_verify is False

    def test_ca_path_accepted_when_exists(self, tmp_path):
        ca = tmp_path / "ca.pem"
        ca.write_text("dummy", encoding="utf-8")
        path = _write(
            tmp_path,
            f"""
cluster:
  tls_verify: {ca}
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        cfg = load_nodes_config(path)
        assert cfg.tls_verify == str(ca)

    def test_ca_path_missing_raises(self, tmp_path):
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: /chemin/inexistant/ca.pem
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        with pytest.raises(ValueError, match="inexistant"):
            load_nodes_config(path)

    def test_invalid_type_raises(self, tmp_path):
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: 42
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        with pytest.raises(ValueError, match="tls_verify"):
            load_nodes_config(path)

    def test_false_logs_warning(self, tmp_path, caplog):
        """tls_verify: false doit émettre un warning explicite au chargement,
        symétrique au warning HTTP en clair. La valeur résolue reste False
        (rétrocompat)."""
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: false
nodes:
  - id: a
    base_url: http://a:9443
""",
        )
        with caplog.at_level(logging.WARNING):
            cfg = load_nodes_config(path)
        assert cfg.tls_verify is False
        assert any(
            "tls_verify=false" in r.message and "DÉSACTIVÉE" in r.message
            for r in caplog.records
        )

    def test_ca_path_does_not_log_tls_disabled_warning(self, tmp_path, caplog):
        """Un chemin de CA valide ne doit pas déclencher le warning de
        désactivation TLS (comportement nominal inchangé)."""
        ca = tmp_path / "ca.pem"
        ca.write_text("dummy", encoding="utf-8")
        path = _write(
            tmp_path,
            f"""
cluster:
  tls_verify: {ca}
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        with caplog.at_level(logging.WARNING):
            load_nodes_config(path)
        assert not any("DÉSACTIVÉE" in r.message for r in caplog.records)

    def test_true_does_not_log_tls_disabled_warning(self, tmp_path, caplog):
        """tls_verify: true (implicite ou explicite) ne déclenche pas le
        warning de désactivation TLS."""
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: true
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        with caplog.at_level(logging.WARNING):
            load_nodes_config(path)
        assert not any("DÉSACTIVÉE" in r.message for r in caplog.records)

    def test_https_with_false_logs_strong_warning_but_not_blocked_by_default(
        self, tmp_path, caplog, monkeypatch
    ):
        """https:// + tls_verify=false est une incohérence (TLS activé mais
        jamais vérifié). Par défaut (sans CLUSTER_STRICT_TLS_VERIFY), on ne
        bloque pas le chargement — pour ne pas casser les configs de dev
        existantes avec certs auto-signés — mais on émet un warning fort et
        explicite en plus du warning générique tls_verify=false."""
        monkeypatch.delenv("CLUSTER_STRICT_TLS_VERIFY", raising=False)
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: false
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        with caplog.at_level(logging.WARNING):
            cfg = load_nodes_config(path)
        assert cfg.tls_verify is False
        assert any("incohérente" in r.message for r in caplog.records)

    def test_https_with_false_raises_when_strict_env_set(
        self, tmp_path, monkeypatch
    ):
        """Avec CLUSTER_STRICT_TLS_VERIFY=true (opt-in), la combinaison
        https:// + tls_verify=false fait échouer le chargement (fail-fast
        strict, réservé aux déploiements qui l'activent explicitement)."""
        monkeypatch.setenv("CLUSTER_STRICT_TLS_VERIFY", "true")
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: false
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        with pytest.raises(ValueError, match="incohérente"):
            load_nodes_config(path)

    def test_https_with_false_strict_env_false_does_not_raise(
        self, tmp_path, monkeypatch
    ):
        """CLUSTER_STRICT_TLS_VERIFY positionné à une valeur falsy ne doit
        pas activer le mode strict."""
        monkeypatch.setenv("CLUSTER_STRICT_TLS_VERIFY", "false")
        path = _write(
            tmp_path,
            """
cluster:
  tls_verify: false
nodes:
  - id: a
    base_url: https://a:9443
""",
        )
        cfg = load_nodes_config(path)
        assert cfg.tls_verify is False


# ── Validation des nœuds ─────────────────────────────────────────────────────

class TestNodeValidation:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="introuvable"):
            load_nodes_config(tmp_path / "absent.yaml")

    def test_no_nodes_key(self, tmp_path):
        path = _write(tmp_path, "cluster: {}\n")
        with pytest.raises(ValueError, match="nodes"):
            load_nodes_config(path)

    def test_empty_nodes_list(self, tmp_path):
        path = _write(tmp_path, "nodes: []\n")
        with pytest.raises(ValueError, match="liste non vide"):
            load_nodes_config(path)

    def test_nodes_not_a_list(self, tmp_path):
        path = _write(tmp_path, "nodes: not-a-list\n")
        with pytest.raises(ValueError, match="liste"):
            load_nodes_config(path)

    def test_duplicate_id_raises(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: https://x:9443
  - id: a
    base_url: https://y:9443
""",
        )
        with pytest.raises(ValueError, match="dupliqué"):
            load_nodes_config(path)

    def test_duplicate_url_raises(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: https://x:9443
  - id: b
    base_url: https://x:9443
""",
        )
        with pytest.raises(ValueError, match="base_url dupliquée"):
            load_nodes_config(path)

    def test_id_empty_raises(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: ""
    base_url: https://x:9443
""",
        )
        with pytest.raises(ValueError, match="sans 'id'"):
            load_nodes_config(path)

    def test_id_invalid_chars_raises(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: "Bad/Node"
    base_url: https://x:9443
""",
        )
        with pytest.raises(ValueError, match="invalide"):
            load_nodes_config(path)

    def test_base_url_missing(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
""",
        )
        with pytest.raises(ValueError, match="base_url manquante"):
            load_nodes_config(path)

    def test_base_url_invalid_scheme(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: ftp://x:9443
""",
        )
        with pytest.raises(ValueError, match="http"):
            load_nodes_config(path)

    def test_base_url_with_path_rejected(self, tmp_path):
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: https://x:9443/some/path
""",
        )
        with pytest.raises(ValueError, match="chemin"):
            load_nodes_config(path)

    def test_http_logged_warning_but_accepted(self, tmp_path, caplog):
        import logging
        path = _write(
            tmp_path,
            """
nodes:
  - id: a
    base_url: http://x:9443
""",
        )
        with caplog.at_level(logging.WARNING):
            cfg = load_nodes_config(path)
        assert cfg.nodes[0].base_url == "http://x:9443"
        assert any("HTTP en clair" in r.message for r in caplog.records)


# ── Durcissement de base_url et des clés (audit) ─────────────────────────────

class TestHardening:
    @pytest.mark.parametrize("second", [
        "https://A.local:9443",
        "https://a.local:9443/",
        "HTTPS://a.LOCAL:9443",
    ])
    def test_duplicate_url_is_normalised(self, tmp_path, second):
        path = _write(tmp_path, f"""
nodes:
  - id: n1
    base_url: https://a.local:9443
  - id: n2
    base_url: {second}
""")
        with pytest.raises(ValueError, match="dupliquée"):
            load_nodes_config(path)

    def test_default_port_is_equivalent(self, tmp_path):
        path = _write(tmp_path, """
nodes:
  - id: n1
    base_url: https://a.local
  - id: n2
    base_url: https://a.local:443
""")
        with pytest.raises(ValueError, match="dupliquée"):
            load_nodes_config(path)

    def test_different_ports_stay_distinct(self, tmp_path):
        path = _write(tmp_path, """
nodes:
  - id: n1
    base_url: https://a.local:9443
  - id: n2
    base_url: https://a.local:9444
""")
        assert len(load_nodes_config(path).nodes) == 2

    @pytest.mark.parametrize("url", [
        "https://user:pw@a.local:9443",
        "https://a.local:9443?x=1",
        "https://a.local:9443#frag",
    ])
    def test_userinfo_query_fragment_rejected(self, tmp_path, url):
        path = _write(tmp_path, f"""
nodes:
  - id: n1
    base_url: "{url}"
""")
        with pytest.raises(ValueError, match="base_url"):
            load_nodes_config(path)

    @pytest.mark.parametrize("port", ["99999", "abc", "0"])
    def test_invalid_port_rejected_at_load(self, tmp_path, port):
        path = _write(tmp_path, f"""
nodes:
  - id: n1
    base_url: https://a.local:{port}
""")
        with pytest.raises(ValueError, match="port"):
            load_nodes_config(path)

    def test_unknown_key_rejected_and_named(self, tmp_path):
        path = _write(tmp_path, """
nodes:
  - id: n1
    base_url: https://a.local:9443
    descripton: typo
""")
        with pytest.raises(ValueError, match="descripton"):
            load_nodes_config(path)

    def test_documented_keys_accepted(self, tmp_path):
        path = _write(tmp_path, """
nodes:
  - id: n1
    base_url: https://a.local:9443
    description: ok
""")
        assert load_nodes_config(path).nodes[0].description == "ok"


# ── Drain de boot (clé `draining`) ──────────────────────────────────────────

class TestDraining:
    def test_draining_is_optional_and_defaults_to_false(self, tmp_path):
        path = _write(tmp_path, """
nodes:
  - id: n1
    base_url: https://a.local:9443
  - id: n2
    base_url: https://b.local:9443
    draining: true
  - id: n3
    base_url: https://c.local:9443
    draining: false
""")
        cfg = load_nodes_config(path)
        assert [(n.id, n.draining) for n in cfg.nodes] == [
            ("n1", False), ("n2", True), ("n3", False),
        ]

    @pytest.mark.parametrize("value", ['"true"', "yes-please", "1", "0", "null", "[]"])
    def test_draining_must_be_a_real_boolean(self, tmp_path, value):
        path = _write(tmp_path, f"""
nodes:
  - id: n1
    base_url: https://a.local:9443
    draining: {value}
""")
        with pytest.raises(ValueError, match="draining"):
            load_nodes_config(path)
