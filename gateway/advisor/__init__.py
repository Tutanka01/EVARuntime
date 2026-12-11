"""
Conseiller de modèles : des constats expliqués plutôt que des réglages figés.

Sous-modules purs (aucun I/O sauf mention) :

- `compat`  : compatibilité draft/cible, règle exacte de llama.cpp ;
- `memory`  : budget mémoire d'une configuration, estimé puis mesuré ;
- `rules`   : constats, chacun avec son pourquoi, son impact et son correctif ;
- `drafts`  : candidats draft sur disque et sur Hugging Face (I/O isolées) ;
- `usage`   : profil de trafic observé dans `usage_log` (I/O base de données) ;
- `report`  : assemble le rapport servi à la console.
"""
