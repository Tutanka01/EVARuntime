"""
Erreurs de la queue d'admission VRAM, partagées par les modes local et cluster.

Module feuille (aucun import applicatif) : `cluster.cluster_manager` les lève
sans importer `model_manager`, qui construit lui-même le `ClusterManager`
(cycle d'import). `model_manager` les réexporte, et `proxy.py` comme
`admin.py` les traduisent en 503 + `Retry-After` quel que soit le mode.
"""
from __future__ import annotations


class CapacityQueueError(RuntimeError):
    """Erreur temporaire liée à la queue d'admission VRAM."""


class CapacityQueueFull(CapacityQueueError):
    """La queue d'admission est pleine."""


class CapacityQueueTimeout(CapacityQueueError):
    """La requête a trop attendu une libération de capacité."""
