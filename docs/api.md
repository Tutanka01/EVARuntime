# Guide utilisateur — API EVARuntime (OpenAI-compatible)

Ce guide s'adresse aux utilisateurs (chercheurs, ingénieurs, stagiaires…) qui
souhaitent exploiter le service d'inférence de grands modèles de langage (LLM)
servi par la gateway EVARuntime depuis leurs scripts, notebooks ou applications.

L'API est **entièrement compatible avec le standard OpenAI** : tout code existant
utilisant `openai-python`, LangChain, LiteLLM ou `curl` fonctionnera sans modification,
en changeant uniquement l'URL de base et la clé d'authentification.

> Si vous utilisez un service maintenu par un tiers, le moyen d'obtenir une clé
> est défini par l'administrateur du service (voir
> [section 1](#1-obtenir-une-clé-api)).

Le contrat machine correspondant est versionné dans
[`docs/openapi.json`](openapi.json) (OpenAPI 3.1). Il décrit les routes, les
corps acceptés et les enveloppes d'erreur, et sert à générer un client. La
gateway ne sert pas ce schéma en ligne : la forme des routes `/admin/*` n'a pas
à être publiée à tout porteur de clé. Un test de CI échoue si le fichier ne
correspond plus au code, donc il reflète la version déployée.

---

## Table des matières

1. [Obtenir une clé API](#1-obtenir-une-clé-api)
2. [Premier test — curl](#2-premier-test--curl)
3. [Python — openai-python](#3-python--openai-python)
4. [Python — requêtes HTTP directes (httpx)](#4-python--requêtes-http-directes-httpx)
5. [Streaming](#5-streaming)
6. [Paramètres de génération](#6-paramètres-de-génération)
   - [6.1 Paramètres standard OpenAI](#61-paramètres-standard-openai)
   - [6.2 Paramètres avancés de sampling (llama.cpp)](#62-paramètres-avancés-de-sampling-llamacpp)
7. [Endpoints natifs llama.cpp](#7-endpoints-natifs-llamacpp)
8. [Intégration LangChain](#8-intégration-langchain)
9. [JavaScript / Node.js](#9-javascript--nodejs)
10. [Comportement au premier appel](#10-comportement-au-premier-appel)
11. [Codes d'erreur et solutions](#11-codes-derreur-et-solutions)
12. [Limites et quotas](#12-limites-et-quotas)
13. [Exemples complets par cas d'usage](#13-exemples-complets-par-cas-dusage)

---

## 1. Obtenir une clé API

Deux situations sont possibles : vous **administrez votre propre installation**
de la gateway, ou vous êtes l'**utilisateur d'un service déjà déployé**.

### Vous administrez votre propre installation

Sur la machine où la gateway est installée, la CLI crée l'utilisateur puis sa
clé API. La clé brute n'est affichée **qu'une seule fois** et n'est jamais
stockée côté serveur (seule son empreinte SHA-256 est conservée) — copiez-la
immédiatement.

```bash
# Créer l'utilisateur, puis sa clé API (remplacez <username>)
eva add-user <username>
eva create-key <username> --name <nom_de_cle>
```

`eva` est l'alias court de `evaruntime`, la commande posée par l'installeur ;
`evaruntime setup` crée déjà un premier utilisateur et sa clé.

> Les routes `/v1/*` s'authentifient avec cette **clé API utilisateur**
> (`llmgw-…`), et non avec `ADMIN_SECRET`, qui ne protège que les routes
> administratives `/admin/*`. Le parcours complet « installation locale →
> première requête authentifiée » est décrit dans le
> [guide de déploiement](deployment.md#première-requête-authentifiée).

### Vous utilisez un service maintenu par un administrateur

L'accès au service est nominatif. Pour en bénéficier, contactez l'administrateur
du service en précisant votre nom, votre adresse email et le cadre d'utilisation
prévu (thèse, enseignement, projet de recherche, stage, etc.).

Vous recevrez une clé au format suivant :
```
llmgw-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
```

> **Important :** la clé brute vous est transmise **une seule fois** et n'est jamais
> stockée côté serveur (seule son empreinte SHA-256 est conservée). En cas de perte,
> il faudra en générer une nouvelle et révoquer l'ancienne.

### Règles de sécurité

La clé API est un secret d'authentification personnel. Les règles suivantes sont
impératives :

- Ne **jamais** la committer dans un dépôt Git, même privé
- Ne **jamais** la partager par email ou messagerie non chiffrée
- Ne **jamais** la placer en dur dans le code source
- Ne **jamais** la publier dans un notebook Jupyter partagé

### Bonne pratique — stocker la clé hors du code

La méthode recommandée est d'utiliser une variable d'environnement :

```bash
# À ajouter dans ~/.bashrc ou ~/.zshrc
export EVA_API_KEY="llmgw-votre_cle_ici"

# Pour un projet Python : utiliser un fichier .env exclu du contrôle de version
echo "EVA_API_KEY=llmgw-votre_cle_ici" >> .env
echo ".env" >> .gitignore
```

En Python, la clé se lit simplement ainsi, sans jamais l'écrire dans le code :

```python
import os
api_key = os.environ["EVA_API_KEY"]
```

---

## 2. Premier test — curl

Avant d'écrire un script Python complet, il est utile de vérifier que le service
répond et d'explorer les modèles disponibles. L'outil `curl` est idéal pour cela.

Les exemples ci-dessous utilisent le chemin **local direct**
`http://127.0.0.1:8000` — celui qu'écoute la gateway immédiatement après une
installation (l'unité systemd lie uvicorn à `127.0.0.1:8000`). Une fois la
gateway exposée derrière nginx/TLS, le même chemin est servi sous une URL
publique (`https://gateway.example.com` ou votre domaine), sans changer quoi
que ce soit d'autre dans les requêtes.

### Vérifier l'état du service

Cet endpoint ne requiert pas d'authentification et indique si le service est opérationnel.
Les identifiants des modèles chargés et l'occupation VRAM ne sont renvoyés qu'à un
appelant qui présente `ADMIN_SECRET` — sans quoi `/health`, qui est publique et
traverse le filtrage IP de `/admin/`, publierait l'inventaire des modèles à tout venant.

```bash
curl -s http://127.0.0.1:8000/health
```

Réponse attendue (appel anonyme) :
```json
{"status": "ok"}
```

Avec `Authorization: Bearer $ADMIN_SECRET` :
```json
{
  "status": "ok",
  "models_loaded": [],
  "vram_used_gb": 0.0,
  "vram_available_gb": 43.6
}
```

`/health` est une sonde de **liveness** : elle confirme seulement que le process
répond. Un service `ok` sans modèle chargé reste capable de servir une requête
(le modèle chargera à la demande).

### Vérifier la disponibilité — `/ready`

`GET /ready` (non authentifié) est une sonde de **readiness** distincte : elle
indique si la gateway peut effectivement **servir** au moins une requête
d'inférence maintenant. Utile pour un load balancer ou un script qui veut éviter
d'envoyer du trafic à une instance saturée.

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/ready
```

- **`200`** — au moins un modèle est déjà chargé, **ou** il reste de la capacité
  pour en charger un (mode local) / au moins un nœud est online (mode cluster) :

  ```json
  {"status": "ready", "models_ready": ["qwen3.5-9b-q5_k_m"], "vram_available_gb": 12.4}
  ```

- **`503`** — aucun modèle prêt **et** aucune capacité (ou tous les nœuds
  offline). Le corps précise la raison (`no_model_ready_and_no_capacity` ou
  `all_nodes_offline`) sans divulguer d'infrastructure :

  ```json
  {"status": "not_ready", "models_ready": [], "vram_available_gb": 0.0,
   "reason": "no_model_ready_and_no_capacity"}
  ```

### Lister les modèles disponibles

Cette route est **authentifiée** avec une clé API utilisateur (`llmgw-…`), pas
avec le secret administratif `ADMIN_SECRET`. Chaque entrée porte un champ `id` :
c'est cet identifiant, défini dans `models.yaml`, qu'il faut envoyer dans le
champ `model` d'une requête de génération — pas le nom du fichier `.gguf`.

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $EVA_API_KEY" | python3 -m json.tool
```

### Détail d'un modèle — `GET /v1/models/{model_id}`

Contrat OpenAI « retrieve model » (`openai.models.retrieve()`). Renvoie la même
entrée que la liste, pour un identifiant unique :

```bash
curl -s http://127.0.0.1:8000/v1/models/qwen3.5-9b-q5_k_m \
  -H "Authorization: Bearer $EVA_API_KEY" | python3 -m json.tool
```

```json
{
  "id": "qwen3.5-9b-q5_k_m",
  "object": "model",
  "created": 1704067200,
  "owned_by": "local-uppa",
  "description": "Modèle léger — latence réduite"
}
```

Un identifiant inconnu **ou désactivé** renvoie `404` avec
`"type": "model_not_found"` : la liste n'annonce pas les modèles désactivés, et
cette route ne révèle pas leur existence.

### Voir l'état de la queue VRAM

Cet endpoint est authentifié avec une clé API utilisateur normale. Il expose
uniquement l'état minimal de la queue d'admission, sans révéler les modèles
chargés, les chemins fichiers ou le détail VRAM.

```bash
curl -s http://127.0.0.1:8000/v1/capacity \
  -H "Authorization: Bearer $EVA_API_KEY" | python3 -m json.tool
```

Réponse exemple :

```json
{
  "object": "capacity_queue",
  "mode": "local",
  "available": true,
  "enabled": true,
  "status": "idle",
  "waiters": 0,
  "max_waiters": 100,
  "timeout_seconds": 120,
  "retry_after_seconds": 10
}
```

`status` vaut `idle`, `waiting`, `full`, `disabled` ou `unavailable`.

### Voir sa consommation — `GET /v1/me`

Renvoie le compte du porteur de la clé, et lui seul. L'appel ne consomme pas la
limite de débit.

```bash
curl -s http://127.0.0.1:8000/v1/me \
  -H "Authorization: Bearer $EVA_API_KEY" | python3 -m json.tool
```

```json
{
  "object": "account",
  "username": "camille.r",
  "rpm_limit": 20,
  "monthly_token_limit": 2000000,
  "used_30d": 1312000
}
```

`used_30d` compte les tokens des 30 derniers jours glissants, requêtes en cours
comprises : c'est la valeur comparée à `monthly_token_limit` pour le quota. Une
limite à `0` signifie « sans limite ».

### Discuter dans le navigateur — `GET /chat/`

`https://gateway.example.com/chat/` ouvre une page de discussion : collez votre
clé API, choisissez un modèle, écrivez. Elle passe par `/v1/chat/completions`,
donc avec vos limites et votre quota habituels.

La conversation disparaît avec l'onglet ou au rechargement. La clé est oubliée à
la fermeture de l'onglet, sauf si vous cochez « Rester connecté sur cet appareil » :
elle reste alors dans ce navigateur (`localStorage`) jusqu'à « Se déconnecter ».
Ne cochez pas cette case sur un poste partagé. Chaque message renvoie toute la conversation au modèle : une longue
discussion consomme donc de plus en plus de tokens par message.

Sous chaque réponse, la vitesse de génération s'affiche en tokens par seconde.
Cliquez dessus pour le détail : attente, réflexion, écriture,
durée totale, modèle, tokens écrits, lus et déjà en mémoire (cache). Une réponse arrêtée en route
n'a que ses durées : le serveur n'envoie les autres chiffres qu'à la fin.

### Première requête de génération

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $EVA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b-q5_k_m",
    "messages": [
      {"role": "user", "content": "Explique le théorème de Bayes en 3 phrases."}
    ]
  }' | python3 -m json.tool
```

Réponse attendue :
```json
{
   "id": "chatcmpl-abc123",
   "object": "chat.completion",
   "model": "qwen3.5-9b-q5_k_m",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Le théorème de Bayes décrit comment mettre à jour..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 28,
    "completion_tokens": 87,
    "total_tokens": 115
  }
}
```

> **`usage.prompt_tokens` et le cache de prompt.** Le compte inclut les tokens du
> prompt que le serveur a resservis depuis son cache : un prompt qui commence comme
> le précédent (même prompt système, même historique) n'en recalcule que la fin.
> La réponse peut porter un objet `timings` de llama-server (extension, relayé tel
> quel). La gateway n'en conserve que quatre nombres dans son historique d'usage
> (tokens servis par le cache, temps de traitement du prompt, temps de génération,
> délai du premier token) : jamais le texte de la requête ni de la réponse.

> **Première requête lente ?** C'est normal. Si le modèle n'est pas encore en mémoire,
> il lui faut 60 à 90 secondes pour se charger (modèle 70B) ou 10 à 20 secondes (8B).
> Les requêtes suivantes seront nettement plus rapides. Ce mécanisme est détaillé
> à la [section 10](#10-comportement-au-premier-appel).

---

## 3. Python — openai-python

La bibliothèque officielle `openai` est la méthode recommandée pour Python. Elle gère
automatiquement la sérialisation JSON, le streaming et la gestion de base des erreurs.
La reconfigurer pour pointer vers votre gateway ne demande qu'un seul changement.

### Installation

```bash
pip install openai
```

### Configuration du client

```python
from openai import OpenAI
import os

client = OpenAI(
    base_url="https://gateway.example.com/v1",  # seul changement par rapport à OpenAI
    api_key=os.environ["EVA_API_KEY"],
    timeout=120.0,  # le modèle peut mettre jusqu'à 90s à se charger la première fois
)
```

### Requête simple

```python
response = client.chat.completions.create(
    model="qwen3.5-9b-q5_k_m",
    messages=[
        {"role": "system", "content": "Tu es un assistant de recherche scientifique."},
        {"role": "user",   "content": "Quelles sont les principales limites des LLMs actuels ?"}
    ],
)

print(response.choices[0].message.content)
print(f"\n--- Tokens utilisés : {response.usage.total_tokens} ---")
```

### Choisir le bon modèle

Le champ `model` détermine quel modèle traite la requête. Pour connaître les modèles
actuellement activés :

```python
models = client.models.list()
for m in models.data:
    print(m.id)
```

Le choix dépend du compromis qualité/latence souhaité :

```python
# Modèle principal — qualité maximale, temps de chargement ~90s
response = client.chat.completions.create(
    model="qwen3.5-9b-q5_k_m",
    messages=[{"role": "user", "content": "Analyse en détail ce texte..."}],
)

# Modèle léger — latence réduite, chargement ~15s, suffisant pour de nombreuses tâches
response = client.chat.completions.create(
    model="qwen3.5-9b-q5_k_m",
    messages=[{"role": "user", "content": "Résume en 2 phrases."}],
)
```

### Conversation multi-tours

Les LLMs sont des modèles *stateless* : ils ne mémorisent rien entre deux requêtes.
Pour maintenir un contexte conversationnel, il faut transmettre l'historique complet
à chaque appel.

```python
def chat(messages: list[dict], model: str = "qwen3.5-9b-q5_k_m") -> str:
    """Envoie une conversation et retourne la réponse du modèle."""
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=2048,
        temperature=0.7,
    )
    return response.choices[0].message.content


# Construction de la conversation
conversation = [
    {"role": "system", "content": "Tu es un expert en traitement du langage naturel."}
]

# Tour 1
conversation.append({"role": "user", "content": "Qu'est-ce qu'un transformer ?"})
reply = chat(conversation)
conversation.append({"role": "assistant", "content": reply})
print("Assistant :", reply)

# Tour 2 — le modèle voit l'intégralité de l'échange précédent
conversation.append({"role": "user", "content": "Et le mécanisme d'attention ?"})
reply = chat(conversation)
print("Assistant :", reply)
```

### Gestion robuste des erreurs

Dans un pipeline de traitement automatique, les erreurs passagères sont inévitables :
queue VRAM saturée ou expirée (503), limite de débit dépassée (429), perte réseau
transitoire. En fonctionnement normal, la gateway attend déjà le chargement ou la
libération VRAM avant de répondre ; un 503 signifie que l'attente bornée a expiré
ou que la queue est pleine.

```python
import time
from openai import OpenAI, APIStatusError, APITimeoutError, APIConnectionError

client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=120.0,
    max_retries=0,  # on gère les relances manuellement pour plus de contrôle
)


def query_with_retry(
    messages: list[dict],
    model: str = "qwen3.5-9b-q5_k_m",
    max_attempts: int = 3,
) -> str:
    """
    Envoie une requête avec relances automatiques.

    Gère spécifiquement :
    - 503 : queue VRAM pleine/expirée ou backend temporairement indisponible
    - 429 : la limite de débit est atteinte — attendre 60s
    - timeout réseau — attendre et réessayer
    """
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=2048,
            )
            return response.choices[0].message.content

        except APIStatusError as e:
            if e.status_code == 503:
                wait = int(e.response.headers.get("Retry-After", 30 * attempt))
                print(f"Service temporairement indisponible, attente {wait}s (tentative {attempt}/{max_attempts})…")
                time.sleep(wait)
            elif e.status_code == 429:
                print("Limite de débit atteinte, attente 60s…")
                time.sleep(60)
            elif e.status_code == 401:
                raise ValueError("Clé API invalide ou révoquée.") from e
            elif e.status_code == 404:
                raise ValueError(f"Modèle '{model}' inconnu ou désactivé — vérifier GET /v1/models.") from e
            else:
                raise

        except APITimeoutError:
            print(f"Timeout réseau (tentative {attempt}/{max_attempts})…")
            time.sleep(10 * attempt)

        except APIConnectionError:
            print(f"Serveur injoignable (tentative {attempt}/{max_attempts})…")
            time.sleep(5 * attempt)

    raise RuntimeError(f"Échec après {max_attempts} tentatives.")


# Utilisation
result = query_with_retry([{"role": "user", "content": "Résume ce paragraphe : …"}])
print(result)
```

---

## 4. Python — requêtes HTTP directes (httpx)

Si vous préférez ne pas dépendre de la bibliothèque `openai`, vous pouvez effectuer
des requêtes HTTP directement. La bibliothèque `httpx` est recommandée : elle supporte
aussi bien le mode synchrone qu'asynchrone, et offre une gestion du timeout plus fine.

```python
import httpx
import os

API_URL = "https://gateway.example.com/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {os.environ['EVA_API_KEY']}",
    "Content-Type": "application/json",
}


def ask(
    prompt: str,
    model: str = "qwen3.5-9b-q5_k_m",
    system: str = "Tu es un assistant utile.",
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
        "max_tokens": 1024,
        "temperature": 0.7,
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(API_URL, json=payload, headers=HEADERS)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


print(ask("Quelle est la capitale de la France ?"))
```

---

## 5. Streaming

Le streaming permet de recevoir la réponse **token par token**, comme sur une interface
conversationnelle classique. Il est particulièrement utile pour les longues générations,
car l'utilisateur perçoit une réactivité immédiate plutôt qu'un long silence suivi d'un
bloc de texte.

### Python — openai-python

```python
# Affiche chaque token dès sa génération
stream = client.chat.completions.create(
    model="qwen3.5-9b-q5_k_m",
    messages=[{"role": "user", "content": "Rédige une introduction sur les transformers."}],
    stream=True,
    max_tokens=1024,
)

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)

print()  # retour à la ligne en fin de génération
```

### Streaming avec collecte du résultat complet

```python
def stream_and_collect(
    messages: list[dict],
    model: str = "qwen3.5-9b-q5_k_m",
) -> str:
    """Affiche les tokens au fil de la génération et retourne le texte complet."""
    full_text = ""
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        print(delta, end="", flush=True)
        full_text += delta
    print()
    return full_text


text = stream_and_collect([
    {"role": "user", "content": "Liste 5 avantages du RAG (Retrieval-Augmented Generation)."}
])
# Le texte intégral est maintenant disponible dans `text`
```

### Streaming asynchrone (FastAPI / asyncio)

Pour les applications web ou tout code basé sur `asyncio` :

```python
import asyncio
from openai import AsyncOpenAI

async_client = AsyncOpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=120.0,
)


async def stream_response(prompt: str, model: str = "qwen3.5-9b-q5_k_m"):
    async with async_client.beta.chat.completions.stream(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        async for text in stream.text_stream:
            print(text, end="", flush=True)
    print()


asyncio.run(stream_response("Explique le fine-tuning en 5 points."))
```

### curl — streaming SSE

```bash
curl -sN https://gateway.example.com/v1/chat/completions \
  -H "Authorization: Bearer $EVA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b-q5_k_m",
    "messages": [{"role": "user", "content": "Compte jusqu'\''à 5 lentement."}],
    "stream": true
  }'

# Chaque ligne reçue ressemble à :
# data: {"id":"chatcmpl-...","choices":[{"delta":{"content":"1"},...}]}
# data: {"id":"chatcmpl-...","choices":[{"delta":{"content":","},...}]}
# ...
# data: [DONE]
```

Chaque événement SSE est terminé par exactement une ligne vide (`\n\n`), et un
événement du backend sur plusieurs lignes (`event:` + `data:`) arrive entier.
Fermer la connexion interrompt la génération côté serveur, en streaming comme
sans streaming : un client qui abandonne ne consomme plus de GPU.

### Modèles de raisonnement et appels d'outils

Les backends compatibles DeepSeek peuvent séparer la phase de raisonnement de
la réponse finale avec l'extension `reasoning_content`. EVARuntime conserve ce
champ tel quel, en streaming comme dans une réponse classique :

```text
data: {"choices":[{"delta":{"reasoning_content":"Analysons le problème..."}}]}
data: {"choices":[{"delta":{"content":"La réponse est..."}}]}
```

Cette extension n'appartient pas au schéma OpenAI historique. Selon la version
du SDK, elle peut être accessible comme attribut supplémentaire :

```python
for chunk in stream:
    delta = chunk.choices[0].delta
    reasoning = getattr(delta, "reasoning_content", None)
    if reasoning:
        print(reasoning, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

La présence d'une liste `tools` ne change pas ce comportement. Les deltas
`reasoning_content`, `content` et `tool_calls` sont relayés dès leur réception,
sans attendre la fin de la génération. Le client reste responsable de leur
affichage et de l'assemblage des arguments de chaque appel d'outil.

---

## 6. Paramètres de génération

### 6.1 Paramètres standard OpenAI

Ces paramètres sont identiques à ceux de l'API OpenAI et sont documentés dans
la référence officielle. Ils couvrent la grande majorité des besoins courants.

```python
response = client.chat.completions.create(
    model="qwen3.5-9b-q5_k_m",
    messages=[{"role": "user", "content": "Ton message ici"}],

    # ── Longueur de la réponse ────────────────────────────────────────────────
    max_tokens=2048,        # nombre max de tokens à générer (défaut : illimité)

    # ── Créativité / diversité ────────────────────────────────────────────────
    temperature=0.7,        # 0.0 = déterministe · 2.0 = très créatif (défaut : 1.0)
    top_p=0.9,              # nucleus sampling — alternative à temperature

    # ── Contrôle des répétitions ──────────────────────────────────────────────
    frequency_penalty=0.0,  # pénalise les tokens fréquents dans la sortie  (−2 à 2)
    presence_penalty=0.0,   # pénalise tout token déjà apparu dans la sortie (−2 à 2)

    # ── Conditions d'arrêt ────────────────────────────────────────────────────
    stop=["###", "\n\n"],   # séquences qui interrompent la génération

    # ── Mode de livraison ────────────────────────────────────────────────────
    stream=False,           # True pour recevoir les tokens au fil de la génération
)
```

> `max_tokens`, `max_completion_tokens` et `n_predict` n'acceptent qu'un
> **entier positif ou nul**. Une valeur négative (notamment `n_predict: -1`,
> convention llama.cpp pour « jusqu'à remplir le contexte »), un booléen ou une
> chaîne sont refusés en `400`.
> Omettre le champ demande le comportement par défaut du backend. Si le déploiement
> fixe `MAX_NEW_TOKENS_PER_REQUEST` (voir [deployment.md](deployment.md), section
> « Référence de configuration »), une valeur au-delà est refusée en `400` et une
> requête sans borne reçoit cette limite : `finish_reason` vaut alors `length`.

#### Recommandations par cas d'usage

| Cas d'usage | temperature | top_p | max_tokens |
|---|---|---|---|
| Extraction / classification | 0.0–0.2 | — | 256 |
| Réponses factuelles | 0.3–0.5 | — | 1024 |
| Rédaction académique | 0.5–0.7 | 0.9 | 2048 |
| Génération créative | 0.8–1.2 | 0.95 | 4096 |
| Brainstorming | 1.0–1.5 | 0.95 | 2048 |

---

### 6.2 Paramètres avancés de sampling (llama.cpp)

La gateway agit comme un **proxy transparent** : tout paramètre natif de `llama.cpp`
peut être passé directement dans le corps de la requête `/v1/chat/completions`, aux
côtés des paramètres OpenAI standard. Aucune configuration particulière n'est nécessaire.

Avec le SDK `openai-python`, ces paramètres supplémentaires se transmettent via
`extra_body`. Le SDK les fusionne dans le corps JSON avant l'envoi ; `llama-server`
les reçoit et les applique sans distinction.

#### Contrôle du vocabulaire

| Paramètre | Défaut | Description |
|---|---|---|
| `top_k` | 40 | Limite le vocabulaire aux *K* tokens les plus probables à chaque étape |
| `min_p` | 0.05 | Exclut les tokens dont la probabilité est inférieure à 5 % de celle du token le plus probable |

#### Anti-répétition locale

Indispensables pour éviter que le modèle ne tourne en rond dans les générations longues.

| Paramètre | Défaut | Description |
|---|---|---|
| `repeat_last_n` | 64 | Fenêtre (en tokens) analysée pour détecter les répétitions |
| `repeat_penalty` | 1.0 | Intensité de la pénalité (1.1 = légère, 1.3 = forte) |
| `presence_penalty` | 0.0 | Pénalise tout token qui est déjà apparu, quelle que soit sa fréquence |
| `frequency_penalty` | 0.0 | Pénalise les tokens proportionnellement à leur fréquence d'apparition |

#### Sampler DRY — anti-répétition long terme

Conçu pour les générations de plusieurs milliers de mots, le sampler DRY détecte
et pénalise les séquences entières qui se répètent à grande distance, là où
`repeat_penalty` est insuffisant.

| Paramètre | Défaut | Description |
|---|---|---|
| `dry_multiplier` | 0.0 | Intensité (0 = désactivé ; 0.5 recommandé pour les textes longs) |
| `dry_base` | 1.75 | Facteur de base de la pénalité exponentielle |
| `dry_allowed_length` | 2 | Longueur minimale (en tokens) d'une séquence répétée pour être pénalisée |
| `dry_penalty_last_n` | -1 | Fenêtre de recherche (−1 = contexte entier) |

#### Mirostat — contrôle entropique adaptatif

Mirostat est une alternative à `temperature` + `top_p`. Plutôt que de fixer des
seuils de probabilité, il pilote directement l'*entropie* du texte généré, c'est-à-dire
son niveau de prévisibilité. Cela donne une cohérence stylistique plus stable sur
de longues séquences.

| Paramètre | Défaut | Description |
|---|---|---|
| `mirostat` | 0 | 0 = désactivé · 1 = v1 · **2 = v2 (recommandé)** |
| `mirostat_tau` | 5.0 | Entropie cible (valeurs basses → texte plus prévisible) |
| `mirostat_eta` | 0.1 | Taux d'adaptation — laisser à 0.1 dans la quasi-totalité des cas |

#### Samplers complémentaires

| Paramètre | Défaut | Description |
|---|---|---|
| `xtc_probability` | 0.0 | Probabilité d'élaguer les tokens très probables (0 = désactivé) |
| `xtc_threshold` | 0.1 | Seuil de probabilité pour l'élagage XTC |
| `typical_p` | 1.0 | Nucleus sampling « typique » (1.0 = désactivé) |
| `tfs_z` | 1.0 | Tail-free sampling (1.0 = désactivé) |

#### Contrôle d'exécution

| Paramètre | Défaut | Description |
|---|---|---|
| `seed` | aléatoire | Graine pour une génération reproductible (ex. : `42`) |
| `n_predict` | — | Alias de `max_tokens` (entier ≥ 0 ; `-1` est refusé) |
| `ignore_eos` | false | Ignorer le token de fin de séquence (génération forcée) |
| `stop` | — | Séquences d'arrêt — pour les modèles Qwen/ChatML : `["<\|im_end\|>", "<\|endoftext\|>"]` |

#### Exemple — génération longue avec paramètres avancés (Python)

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=600.0,  # prévoir large pour les longues générations
)

response = client.chat.completions.create(
    model="qwen3.5-9b-q5_k_m",
    messages=[
        {
            "role": "system",
            "content": "Tu es un expert en prospective éducative. Rédige un texte académique exhaustif.",
        },
        {
            "role": "user",
            "content": "Rédige un chapitre complet sur : L'IA comme tuteur algorithmique universel.",
        },
    ],

    # ── Paramètres OpenAI standard ────────────────────────────────────────────
    max_tokens=4096,
    temperature=0.8,
    top_p=0.95,
    stop=["<|im_end|>", "<|im_start|>", "<|endoftext|>"],

    # ── Paramètres llama.cpp natifs — fusionnés dans le body par le SDK ────────
    extra_body={
        "top_k": 40,
        "min_p": 0.05,
        "repeat_last_n": 64,
        "repeat_penalty": 1.1,
        "dry_multiplier": 0.5,   # anti-répétition long terme activé
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "seed": 42,              # résultat reproductible
    },
)

print(response.choices[0].message.content)
```

> **Note :** les paramètres passés dans `extra_body` sont transmis tels quels par la gateway
> à `llama-server`, sans filtrage. Tout paramètre natif de `llama.cpp` est donc utilisable.

#### Exemple — curl avec paramètres avancés

Paramètres standard et avancés coexistent dans le même corps JSON, sans imbrication :

```bash
curl -s https://gateway.example.com/v1/chat/completions \
  -H "Authorization: Bearer $EVA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b-q5_k_m",
    "messages": [{"role": "user", "content": "Rédige une introduction sur les LLMs."}],
    "max_tokens": 2048,
    "temperature": 0.8,
    "top_k": 40,
    "min_p": 0.05,
    "repeat_last_n": 64,
    "repeat_penalty": 1.1,
    "dry_multiplier": 0.5,
    "seed": 42
  }'
```

---

## 7. Endpoints natifs llama.cpp

En complément des routes compatibles OpenAI, la gateway expose les endpoints natifs
de `llama.cpp`. Ils bénéficient des mêmes garanties d'authentification, de rate
limiting et de gestion VRAM automatique que les routes standard.

### Completion native — `POST /completion` et `POST /v1/completion`

Contrairement à `/v1/chat/completions` qui attend un tableau `messages` et applique
automatiquement un template de conversation (ChatML, Llama, etc.), cet endpoint
accepte une chaîne brute dans le champ `prompt`. Il est utile pour :

- migrer des scripts `llama.cpp` existants sans les réécrire,
- gérer manuellement le formatage du prompt (ChatML, Alpaca, etc.),
- travailler avec des modèles sans template de conversation.

```bash
curl -s https://gateway.example.com/completion \
  -H "Authorization: Bearer $EVA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b-q5_k_m",
    "prompt": "<|im_start|>user\nQu'\''est-ce qu'\''un LLM ?<|im_end|>\n<|im_start|>assistant\n",
    "n_predict": 512,
    "temperature": 0.7,
    "repeat_penalty": 1.1,
    "stop": ["<|im_end|>", "<|endoftext|>"]
  }'
```

Réponse (format natif llama.cpp — différent du format OpenAI) :

```json
{
  "content": "Un LLM (Large Language Model) est un modèle de langage…",
  "stop": true,
  "tokens_predicted": 87,
  "tokens_evaluated": 42,
  "generation_settings": { "temperature": 0.7, "top_k": 40 }
}
```

> **Attention :** la réponse n'est pas au format OpenAI. Le texte généré se trouve
> dans le champ `content`, et non dans `choices[0].message.content`.

Python avec `httpx` (tous les paramètres avancés disponibles directement dans le body) :

```python
import httpx
import os

response = httpx.post(
    "https://gateway.example.com/completion",
    headers={"Authorization": f"Bearer {os.environ['EVA_API_KEY']}"},
    json={
        "model": "qwen3.5-9b-q5_k_m",
        "prompt": "La photosynthèse est",
        "n_predict": 256,
        "temperature": 0.5,
        "top_k": 40,
        "min_p": 0.05,
        "repeat_last_n": 64,
        "repeat_penalty": 1.1,
        "dry_multiplier": 0.5,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "mirostat": 2,
        "mirostat_tau": 5.0,
        "mirostat_eta": 0.1,
        "seed": 42,
    },
    timeout=120.0,
)

data = response.json()
print(data["content"])
print(f"Tokens prompt : {data['tokens_evaluated']}  |  Tokens générés : {data['tokens_predicted']}")
```

Les deux chemins sont équivalents :
- `POST /completion` — chemin attendu par les scripts `llama.cpp` existants
- `POST /v1/completion` — alias préfixé `/v1/` pour les intégrations qui l'exigent

### Tokenisation — `POST /v1/tokenize`

Compte précisément le nombre de tokens d'un texte **selon le tokenizer exact du modèle**,
avant de l'envoyer. Cela permet d'éviter les erreurs de contexte dépassé, dont la limite
varie selon le modèle et la configuration.

```bash
curl -s https://gateway.example.com/v1/tokenize \
  -H "Authorization: Bearer $EVA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b-q5_k_m",
    "content": "Votre texte à tokeniser ici…"
  }'
# Réponse : {"tokens": [123, 456, 789, ...]}
```

Python — vérifier qu'un prompt tient dans le contexte avant de l'envoyer :

```python
import httpx
import os

def count_tokens(text: str, model: str = "qwen3.5-9b-q5_k_m") -> int:
    """Compte les tokens d'un texte selon le tokenizer exact du modèle cible."""
    r = httpx.post(
        "https://gateway.example.com/v1/tokenize",
        headers={"Authorization": f"Bearer {os.environ['EVA_API_KEY']}"},
        json={"model": model, "content": text},
        timeout=10.0,
    )
    return len(r.json()["tokens"])


MAX_CONTEXT = 32_768  # tokens — dépend du modèle et de la configuration serveur

prompt = open("mon_document_long.txt").read()
n = count_tokens(prompt)

if n > MAX_CONTEXT * 0.8:  # conserver 20 % pour la réponse
    print(f"Prompt trop long ({n} tokens) — le découper en segments plus courts.")
else:
    print(f"OK : {n} tokens  ({MAX_CONTEXT - n} disponibles pour la réponse)")
```

### Détokenisation — `POST /v1/detokenize`

Reconstruit du texte à partir d'une liste d'identifiants de tokens.

```bash
curl -s https://gateway.example.com/v1/detokenize \
  -H "Authorization: Bearer $EVA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b-q5_k_m",
    "tokens": [9468, 17403, 374, 264]
  }'
# Réponse : {"content": "La France est un"}
```

### Embeddings — `POST /v1/embeddings`

Route **standard OpenAI** (`openai.embeddings.create()`), servie par un modèle
d'embedding du registre. Elle n'est jamais streamante : un champ `stream` dans
le corps est ignoré.

**Le modèle cible doit déclarer la capability `embeddings` dans
`models.yaml`.** Sans elle, `llama-server` a été lancé en mode génération et ne
sait pas produire de vecteurs : la gateway refuse donc la requête avec un `400`
`invalid_request_error`, **avant** tout chargement de VRAM, plutôt que de
laisser remonter une erreur opaque du backend.

```bash
curl -s https://gateway.example.com/v1/embeddings \
  -H "Authorization: Bearer $EVA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mon-modele-embeddings",
    "input": ["La France est un pays", "Le Portugal aussi"]
  }' | python3 -m json.tool
```

```json
{
  "object": "list",
  "model": "mon-modele-embeddings",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456, "…"]},
    {"object": "embedding", "index": 1, "embedding": [0.0789, -0.0012, "…"]}
  ],
  "usage": {"prompt_tokens": 14, "total_tokens": 14}
}
```

Python — client `openai` :

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
)

resp = client.embeddings.create(
    model="mon-modele-embeddings",
    input=["La France est un pays", "Le Portugal aussi"],
)
print(len(resp.data[0].embedding))
```

`input` accepte une chaîne ou une liste de chaînes. Comme toute route `/v1/*`,
l'appel est authentifié, rate-limité et journalisé dans `usage_log` — les
tokens du prompt y sont comptés, le nombre de tokens de complétion vaut `0`
(une requête d'embedding n'en génère aucun).

### Récapitulatif des endpoints disponibles

| Endpoint | Entrée | Format de réponse | Usage recommandé |
|---|---|---|---|
| `POST /v1/chat/completions` | `messages` (array) | OpenAI standard | **Par défaut** — template appliqué automatiquement |
| `POST /v1/completions` | `prompt` (string) | OpenAI standard | Legacy text completion |
| `POST /completion` | `prompt` (string) | Natif llama.cpp | Scripts llama.cpp existants |
| `POST /v1/completion` | `prompt` (string) | Natif llama.cpp | Alias de `/completion` |
| `POST /v1/tokenize` | `content` (string) | `{"tokens": [...]}` | Compter les tokens avant envoi |
| `POST /v1/detokenize` | `tokens` (array) | `{"content": "…"}` | Reconstruire du texte depuis des IDs |
| `POST /v1/embeddings` | `input` (string ou array) | OpenAI standard | Vecteurs d'embedding — capability `embeddings` requise |
| `GET /v1/models` | — | OpenAI standard | Lister les modèles activés |
| `GET /v1/models/{model_id}` | — | OpenAI standard | Détail d'un modèle activé ([§2](#2-premier-test--curl)) |
| `GET /v1/capacity` | — | JSON | État de la queue d'admission VRAM ([§2](#2-premier-test--curl)) |
| `GET /v1/me` | — | JSON | Limites et consommation du porteur de la clé ([§2](#2-premier-test--curl)) |
| `GET /chat/` | — | HTML | Page de discussion sans mémoire (sans authentification ; la clé se saisit dans la page) |
| `GET /health` | — | JSON | Liveness du service (sans authentification) |
| `GET /ready` | — | JSON | Readiness — capacité à servir maintenant (sans authentification) |

Tous ces chemins sont exposés sur l'URL publique. Aucun autre n'y répond : les
routes d'administration sont restreintes au réseau privé d'administration par le reverse-proxy,
et tout chemin non listé ici renvoie `404`.

---

## 8. Intégration LangChain

LangChain est un framework Python très utilisé en recherche pour construire des
pipelines NLP complexes : chaînes de traitement, agents, RAG. L'intégration avec
le service est immédiate — il suffit de renseigner l'URL de base et la clé.

### Requête simple

```bash
pip install langchain-openai langchain-core
```

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import os

llm = ChatOpenAI(
    model="qwen3.5-9b-q5_k_m",
    openai_api_base="https://gateway.example.com/v1",
    openai_api_key=os.environ["EVA_API_KEY"],
    temperature=0.7,
    max_tokens=2048,
    request_timeout=120,
)

messages = [
    SystemMessage(content="Tu es un expert en machine learning."),
    HumanMessage(content="Explique le concept de surapprentissage."),
]
response = llm.invoke(messages)
print(response.content)
```

### Pipeline RAG (Retrieval-Augmented Generation)

Le RAG consiste à enrichir un prompt avec des extraits pertinents issus d'un corpus
de documents, ce qui améliore considérablement la précision des réponses sur un domaine
spécifique. L'exemple ci-dessous combine le LLM servi par la gateway avec des embeddings
calculés localement (sans appel à un service externe).

```bash
pip install langchain-community faiss-cpu sentence-transformers
```

```python
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

# LLM — servi par la gateway
llm = ChatOpenAI(
    model="qwen3.5-9b-q5_k_m",
    openai_api_base="https://gateway.example.com/v1",
    openai_api_key=os.environ["EVA_API_KEY"],
    temperature=0.0,
)

# Documents à indexer
docs = [
    Document(page_content="Le L40S est un GPU Ada Lovelace 48 Go…", metadata={"source": "doc1"}),
    Document(page_content="llama.cpp permet l'inférence locale…",   metadata={"source": "doc2"}),
]

# Embeddings calculés localement avec un modèle HuggingFace
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Construction de l'index vectoriel
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Chaîne RAG complète
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
)

result = qa_chain.invoke({"query": "Quelles sont les caractéristiques du L40S ?"})
print(result["result"])
for doc in result["source_documents"]:
    print(f"  Source : {doc.metadata['source']}")
```

---

## 9. JavaScript / Node.js

```bash
npm install openai
```

```javascript
import OpenAI from 'openai';

const client = new OpenAI({
  baseURL: 'https://gateway.example.com/v1',
  apiKey: process.env.EVA_API_KEY,
  timeout: 120_000,  // 120 secondes
});

// Lister les modèles disponibles
const models = await client.models.list();
console.log(models.data.map(m => m.id));

// Requête simple
const response = await client.chat.completions.create({
    model: 'qwen3.5-9b-q5_k_m',
  messages: [
    { role: 'user', content: "Qu'est-ce que la perplexité en NLP ?" }
  ],
  max_tokens: 1024,
});
console.log(response.choices[0].message.content);

// Streaming
const stream = client.chat.completions.stream({
    model: 'qwen3.5-9b-q5_k_m',
  messages: [{ role: 'user', content: 'Explique BERT en détail.' }],
  stream: true,
});

for await (const chunk of stream) {
  const delta = chunk.choices[0]?.delta?.content ?? '';
  process.stdout.write(delta);
}
console.log();
```

---

## 10. Comportement au premier appel

### Chargement à la demande

Les modèles ne sont **pas maintenus en VRAM en permanence**. Cette décision de conception
permet de réduire la consommation électrique d'environ 85 % pendant les périodes d'inactivité
(nuit, week-end), en faisant passer le GPU de ~350 W (inférence) à ~30 W (GPU libre).
Chaque modèle dispose de son propre cycle de chargement/déchargement indépendant.

```
Votre requête arrive (model: "qwen3.5-9b-q5_k_m")
        │
        ▼
Ce modèle est-il chargé en VRAM ?
        │                          │
       OUI                        NON ──► Vérification du budget VRAM
        │                                         │
        │                            Budget suffisant ?
        │                              OUI │   NON ──► Éviction LRU du modèle
        │                                  │              le moins récemment utilisé
        │                    Chargement en cours
        │                    (~60–90s pour 70B · ~15s pour 8B)
        │                    Les requêtes concurrentes attendent
        │                    et sont toutes débloquées simultanément
        ▼
  Réponse générée (~2–30s selon la longueur)
```

**Ce qu'il faut retenir en pratique :**

- La **première requête** vers un modèle après une période d'inactivité peut prendre
  60 à 120 secondes (70B) ou 10 à 20 secondes (8B).
- Les requêtes **suivantes** sont nettement plus rapides (2 à 10 s pour une réponse courte).
- Si le budget VRAM est saturé, le modèle le **moins récemment utilisé** est automatiquement
  déchargé pour libérer de la place (*éviction LRU*).
- Après **5 minutes sans requête**, chaque modèle est déchargé individuellement.
- **Aucune requête n'est perdue** : celles qui arrivent pendant le chargement sont mises
  en file d'attente et traitées dès que le modèle est prêt.

### Gérer ce délai dans votre code

```python
import os
import time
from openai import OpenAI, APIStatusError
import httpx

# Option 1 — timeout long : le plus simple et le plus recommandé.
# Le client attend silencieusement le chargement du modèle.
# 330s couvre le plus lent des modèles activés (les modèles MoE demandent
# jusqu'à ~310s à froid) ; le reverse-proxy, lui, laisse 900s.
client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=330.0,
)
response = client.chat.completions.create(
    model="qwen3.5-9b-q5_k_m",
    messages=[{"role": "user", "content": "Bonjour"}],
)

# Option 2 — interroger la queue d'admission pour anticiper l'attente.
# /health ne renvoie qu'une liveness anonyme : les modèles chargés et la VRAM ne
# sont pas exposés aux clients.
capacity = httpx.get(
    "https://gateway.example.com/v1/capacity",
    headers={"Authorization": f"Bearer {os.environ['EVA_API_KEY']}"},
    timeout=5,
).json()
print("Requêtes en attente :", capacity["waiters"])
```

---

## 11. Codes d'erreur et solutions

### Vue d'ensemble

| Code HTTP | Type d'erreur | Cause probable | Solution |
|---|---|---|---|
| `200` | — | Succès | — |
| `400` | `invalid_request_error` | JSON malformé ou paramètre invalide | Vérifier le corps de la requête |
| `400` | `invalid_request_error` | `max_tokens`, `max_completion_tokens` ou `n_predict` négatif, booléen, non entier ou au-delà de `MAX_NEW_TOKENS_PER_REQUEST` | Omettre le champ ou envoyer un entier positif dans la borne du déploiement |
| `400` | `invalid_request_error` | Modèle sans la capability exigée par la route (`/v1/embeddings`) | Choisir un modèle qui déclare `embeddings` dans `models.yaml` |
| `401` | `authentication_error` | Clé absente, invalide ou révoquée | Vérifier la clé ; contacter l'admin si révoquée |
| `404` | `model_not_found` | Identifiant de modèle inconnu **ou désactivé** | Vérifier l'ID du modèle via `GET /v1/models` |
| `404` | `invalid_request_error` | Route inconnue sous `/v1` | Vérifier l'URL |
| `405` | `invalid_request_error` | Méthode HTTP non autorisée sur une route `/v1` | Utiliser la méthode documentée (en-tête `Allow`) |
| `429` | `rate_limit_error` | Limite de débit RPM dépassée (`Retry-After: 60`) ou quota de tokens sur 30 jours épuisé (sans `Retry-After`) | Consulter `Retry-After` si présent, sinon attendre |
| `503` | `server_error` | Queue VRAM pleine/expirée, aucun nœud avec la capacité (mode cluster), modèle en cours de déchargement, modèle réservé par une mesure de performance de l'administrateur, modèle impossible à charger ou backend temporairement indisponible | Respecter `Retry-After` si présent, sinon attendre 30 à 90 s |
| `504` | `server_error` | Timeout de génération | Réduire `max_tokens` ou simplifier le prompt |
| `502` | `server_error` | Moteur d'inférence injoignable | Transitoire — réessayer dans 30 s |
| `500` | `server_error` | Erreur interne inattendue | Contacter l'admin avec le `X-Request-Id` de la réponse (voir ci-dessous) |

### Format des erreurs

Toutes les erreurs suivent le format OpenAI standard :

```json
{
  "error": {
    "message": "Modèle 'modele-inconnu' introuvable ou désactivé.",
    "type": "model_not_found",
    "code": "404"
  }
}
```

> **Note de confidentialité** : les messages d'erreur ne contiennent jamais de
> détail d'infrastructure (chemins de fichiers, stderr de `llama-server`, URL
> internes, corps HTTP des node-agents). Un échec de chargement renvoie un
> message générique identifiant le modèle ; le détail technique complet reste
> dans les journaux serveur (corrélation avec l'`request_id` du journal
> d'usage).
>
> Pour toute réponse d'erreur JSON (`>= 400`) du moteur d'inférence, le client
> reçoit une enveloppe OpenAI sanitisée : le statut HTTP amont est conservé,
> `error.type` et `error.code` ne sont repris du backend que s'ils sont sûrs
> (`[a-z0-9_]{1,64}`, sinon valeurs génériques), et `error.message` est toujours
> un message générique français. Un corps d'erreur non-JSON reste converti en
> `502` générique. Le corps amont n'est jamais renvoyé au client : un extrait
> borné (2 048 octets, échappé sur une ligne) reste dans les journaux serveur,
> corrélé par l'en-tête `X-Request-Id` / `request_id`. Une réponse `2xx` dont le
> JSON est invalide ou tronqué n'est jamais journalisée dans son corps (statut,
> taille et identifiant seulement).
>
> En mode cluster, tout `503` d'un échec de chargement porte le même message
> générique, « Le modèle est momentanément indisponible ; réessayez plus
> tard. » : jamais d'identifiant de nœud ou d'opération, d'URL, de port ni de
> chemin. Quand la cause est une indisponibilité temporaire (queue
> d'admission, modèle réservé, aucun nœud capable d'accueillir le modèle), la
> réponse porte aussi `Retry-After`
> (`CAPACITY_QUEUE_RETRY_AFTER_SECONDS`).

### Nouvelle tentative transparente (mode cluster)

En mode cluster, si le nœud qui sert le modèle est injoignable (connexion
refusée ou coupée, erreur de protocole) **avant que le moindre octet de la
réponse ne soit parti**, la gateway écarte ce placement et rejoue la requête
**une fois** sur un nouveau placement. Le client ne voit que l'issue finale, et
l'historique d'usage n'en garde qu'une ligne. Pas de nouvelle tentative sur un
timeout de génération, sur une erreur HTTP renvoyée par le moteur, ni une fois
le flux SSE commencé : un flux interrompu se termine par un événement
`error` puis `[DONE]`, comme en mode local. Une requête non streamante
interrompue en cours de génération peut donc être générée deux fois côté
serveur ; le client n'en reçoit qu'une réponse.

### Identifier une requête — `X-Request-Id`

Chaque réponse porte un en-tête `X-Request-Id`, succès comme erreur. C'est
l'identifiant à citer lors d'un signalement : l'administrateur le retrouve
dans le journal d'accès de la gateway et dans l'historique d'usage, sans avoir
besoin de l'heure exacte ni du contenu du prompt.

```bash
curl -s -D - -o /dev/null https://gateway.example.com/v1/models \
  -H "Authorization: Bearer $EVA_API_KEY" | grep -i x-request-id
# x-request-id: 3f0c1f6e-7b1a-4c2e-9a3d-0b5e8f1d2c34
```

Vous pouvez fournir votre propre identifiant pour le faire correspondre à vos
traces applicatives : envoyez `X-Request-Id` dans la requête, il est repris tel
quel dans la réponse, dans les journaux et dans l'historique d'usage.

```python
response = client.chat.completions.with_raw_response.create(
    model="qwen3.5-9b-q5_k_m",
    messages=[{"role": "user", "content": "Bonjour"}],
    extra_headers={"X-Request-Id": "commande-4815"},
)
print(response.headers["x-request-id"])   # commande-4815
```

Contraintes : au plus 64 caractères, parmi `A-Z a-z 0-9 . _ : -`. Un
identifiant qui ne respecte pas ces règles n'est pas refusé — la requête est
servie normalement — mais il est **remplacé** par un identifiant généré, jamais
tronqué ni nettoyé en partie. Un identifiant modifié silencieusement ne
correspondrait plus à celui que votre application conserve, ce qui est pire
qu'un identifiant franchement différent.

### Gestion des erreurs avec openai-python

```python
from openai import (
    OpenAI,
    AuthenticationError,    # 401
    NotFoundError,          # 404 — modèle inconnu ou désactivé
    RateLimitError,         # 429
    APIStatusError,         # 4xx / 5xx génériques
    APITimeoutError,        # timeout réseau
    APIConnectionError,     # connexion impossible
)

client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=120.0,
    max_retries=0,
)

try:
    response = client.chat.completions.create(
        model="qwen3.5-9b-q5_k_m",
        messages=[{"role": "user", "content": "Bonjour"}],
    )
    print(response.choices[0].message.content)

except AuthenticationError:
    print("Erreur 401 : vérifiez votre clé API (variable EVA_API_KEY).")
    print("Contactez l'admin si vous pensez qu'elle a été révoquée.")

except NotFoundError:
    print("Erreur 404 : identifiant de modèle inconnu ou désactivé.")
    print("Listez les modèles disponibles via GET /v1/models.")

except RateLimitError as e:
    retry_after = e.response.headers.get("Retry-After")
    if retry_after:
        wait = int(retry_after)
        print(f"Limite de débit atteinte — réessayer dans {wait} s.")
        time.sleep(wait)
    else:
        print("Quota de tokens sur 30 jours épuisé — demander une augmentation ou attendre.")

except APIStatusError as e:
    if e.status_code == 503:
        print("Modèle en cours de chargement — réessayer dans 30 à 90 s.")
        time.sleep(60)
    elif e.status_code == 504:
        print("Timeout : le prompt est peut-être trop long. Essayez de réduire max_tokens.")
    else:
        print(f"Erreur {e.status_code} : {e.message}")

except APITimeoutError:
    print("Timeout réseau — vérifiez votre connexion au service.")

except APIConnectionError:
    print("Impossible de joindre la gateway — est-elle démarrée et accessible ?")
```

### Erreur 401 — clé invalide

Trois vérifications à effectuer dans l'ordre :

```bash
# 1. La variable d'environnement est-elle définie ?
echo $EVA_API_KEY

# 2. Le mot-clé "Bearer" est-il présent dans le header ?
curl -H "Authorization: Bearer $EVA_API_KEY" …
#                         ↑ obligatoire

# 3. Y a-t-il des espaces ou caractères invisibles dans la clé ?
echo -n "$EVA_API_KEY" | cat -A
```

### Erreur 429 — limite de débit

La limite par défaut est de **20 requêtes par minute**. Dans une boucle de traitement,
espacer les appels de 3 secondes suffit généralement à rester en dessous du seuil.

```python
import time

prompts = ["Question 1", "Question 2", "Question 3", …]

results = []
for i, prompt in enumerate(prompts):
    try:
        r = client.chat.completions.create(
            model="qwen3.5-9b-q5_k_m",
            messages=[{"role": "user", "content": prompt}],
        )
        results.append(r.choices[0].message.content)
    except RateLimitError:
        print(f"Rate limit sur la requête {i} — attente 60 s…")
        time.sleep(60)
        r = client.chat.completions.create(
            model="qwen3.5-9b-q5_k_m",
            messages=[{"role": "user", "content": prompt}],
        )
        results.append(r.choices[0].message.content)

    time.sleep(3)  # ~20 req/min max
```

---

## 12. Limites et quotas

| Limite | Valeur par défaut | Notes |
|---|---|---|
| Requêtes par minute (RPM) | 20 | Ajustable par l'admin sur demande motivée |
| Tokens de contexte max | 32 768 par requête | Prompt + réponse combinés (dépend du modèle) |
| Slots parallèles — modèle 70B | 4 | Partagés entre tous les utilisateurs du même modèle |
| Slots parallèles — modèle 8B | 8 | Indépendants de ceux du 70B |
| Quota de tokens sur 30 jours glissants | Illimité | Configurable par l'admin ; appliqué en temps réel sur une fenêtre glissante de 30 jours (budget en vol réservé avant chargement du modèle, `max_tokens` plafonné au solde restant, coupure SSE avec erreur `429` dès épuisement en streaming) — dépassement → 429 sans `Retry-After` |

> Les slots parallèles sont propres à chaque modèle. Des requêtes simultanées vers le 70B
> et vers le 8B ne se bloquent pas mutuellement.
>
> Une requête transmise au backend puis en échec (502/504/499, timeout ou erreur de lecture en streaming) conserve au moins le prompt estimé dans le quota — et, en non-streaming, la réservation de sortie plafonnée comme complétion estimée — marqué `usage_estimated = 1` dans `usage_log` ; un échec prouvé avant envoi (`ConnectError`, `ConnectTimeout`, `PoolTimeout`) compte zéro (`usage_estimated = 0`).

Si vous avez besoin de limites plus élevées pour un projet spécifique (annotation de corpus,
pipeline d'inférence à grande échelle, etc.), contactez l'admin en précisant le volume attendu.

### Estimer sa consommation de tokens

```python
# Règle approximative : 1 token ≈ 0,75 mot (français ou anglais)
# Un paragraphe de 200 mots représente environ 270 tokens.

# Estimation précise avec tiktoken (tokenizer OpenAI — approximation acceptable)
pip install tiktoken

import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
text = "Votre texte ici…"
tokens = len(enc.encode(text))
print(f"Tokens estimés : {tokens}")

# Pour un comptage exact selon le tokenizer du modèle cible :
# utiliser POST /v1/tokenize (voir section 7)
```

---

## 13. Exemples complets par cas d'usage

### Annotation automatique d'un corpus

Ce script annote le sentiment d'un corpus de textes avec gestion du rate limit,
relances automatiques et sauvegarde progressive des résultats.

```python
"""
Annotation de sentiment sur un corpus de textes.
Gère la limite de débit (429) et sauvegarde au fil du traitement.
"""
import json
import time
import os
from pathlib import Path
from openai import OpenAI, RateLimitError

client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=60.0,
)

SYSTEM_PROMPT = """Tu es un annotateur de sentiment. Pour chaque texte,
réponds UNIQUEMENT avec un JSON valide : {"sentiment": "positif"|"négatif"|"neutre", "score": 0.0-1.0}"""


def annotate_sentiment(text: str) -> dict:
    response = client.chat.completions.create(
        model="qwen3.5-9b-q5_k_m",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": text},
        ],
        max_tokens=64,
        temperature=0.0,  # déterministe : même texte → même annotation
    )
    return json.loads(response.choices[0].message.content)


texts = Path("corpus.txt").read_text().splitlines()
results = []

for i, text in enumerate(texts):
    print(f"[{i+1}/{len(texts)}] {text[:50]}…", end=" ")

    for attempt in range(3):
        try:
            result = annotate_sentiment(text)
            results.append({"text": text, **result})
            print(f"→ {result['sentiment']} ({result['score']:.2f})")
            break
        except RateLimitError:
            print("rate limit, attente 60 s…")
            time.sleep(60)
        except json.JSONDecodeError:
            print("réponse non-JSON, ignorée")
            results.append({"text": text, "sentiment": "erreur", "score": 0.0})
            break

    time.sleep(3)  # rester sous 20 req/min

with open("annotations.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\nTerminé : {len(results)} textes annotés → annotations.json")
```

### Résumé de publications scientifiques

```python
"""
Résumé automatique d'abstracts scientifiques pour un public non-spécialiste.
"""
from openai import OpenAI
import os

client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=120.0,
)


def summarize_abstract(abstract: str, language: str = "français") -> str:
    """Résume un abstract scientifique en 2–3 phrases accessibles."""
    prompt = f"""Résume cet abstract scientifique en {language} en 2 à 3 phrases
claires pour un public non-spécialiste. Mets en avant la contribution principale.

Abstract :
{abstract}"""

    response = client.chat.completions.create(
        model="qwen3.5-9b-q5_k_m",
        messages=[
            {"role": "system", "content": "Tu es un expert en vulgarisation scientifique."},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=256,
        temperature=0.5,
    )
    return response.choices[0].message.content


abstract = """
We present LLaMA, a collection of foundation language models ranging from 7B to 65B parameters.
We train our models on trillions of tokens, and show that it is possible to train state-of-the-art
models using publicly available datasets exclusively, without resorting to proprietary and
inaccessible datasets…
"""

print(summarize_abstract(abstract))
```

### Extraction d'entités nommées

```python
"""
Extraction d'entités nommées depuis des textes de recherche, avec sortie JSON structurée.
"""
import json
from openai import OpenAI
import os

client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=120.0,
)


def extract_entities(text: str) -> dict:
    """Extrait les entités nommées d'un texte et les retourne en JSON."""
    prompt = f"""Extrais les entités nommées du texte suivant.
Réponds UNIQUEMENT avec un JSON valide structuré ainsi :
{{
  "personnes": ["…"],
  "organisations": ["…"],
  "lieux": ["…"],
  "dates": ["…"],
  "concepts_cles": ["…"]
}}

Texte : {text}"""

    response = client.chat.completions.create(
        model="qwen3.5-9b-q5_k_m",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.0,  # extraction → réponse déterministe
    )

    content = response.choices[0].message.content

    # Extraire le bloc JSON si le modèle a ajouté du texte autour
    start = content.find("{")
    end   = content.rfind("}") + 1
    if start >= 0 and end > start:
        content = content[start:end]

    return json.loads(content)


text = """
En 2023, Yann LeCun, directeur scientifique de Meta AI, a présenté ses travaux
sur les architectures Joint Embedding Predictive Architecture (JEPA) à l'université
de New York. Ces travaux s'opposent aux approches génératives popularisées par
OpenAI avec GPT-4.
"""

entities = extract_entities(text)
print(json.dumps(entities, ensure_ascii=False, indent=2))
# {
#   "personnes": ["Yann LeCun"],
#   "organisations": ["Meta AI", "OpenAI"],
#   "lieux": ["New York"],
#   "dates": ["2023"],
#   "concepts_cles": ["JEPA", "GPT-4", "architectures génératives"]
# }
```

### Q&A sur vos propres documents (RAG simple)

Ce patron convient aux corpus de taille modeste (quelques dizaines de documents). Pour
des corpus plus volumineux, préférer LangChain + FAISS (voir [section 8](#8-intégration-langchain)).

```python
"""
RAG sans framework externe : injection des documents dans le contexte du prompt.
"""
from openai import OpenAI
import os

client = OpenAI(
    base_url="https://gateway.example.com/v1",
    api_key=os.environ["EVA_API_KEY"],
    timeout=120.0,
)


def simple_rag(
    question: str,
    documents: list[str],
    model: str = "qwen3.5-9b-q5_k_m",
) -> str:
    """Répond à une question en se basant exclusivement sur les documents fournis."""
    context = "\n\n---\n\n".join(documents)

    prompt = f"""Réponds à la question en te basant UNIQUEMENT sur les documents fournis.
Si la réponse ne s'y trouve pas, indique-le clairement plutôt que d'inventer.

Documents :
{context}

Question : {question}"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Tu es un assistant de recherche documentaire rigoureux."},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=1024,
        temperature=0.2,  # peu de créativité : on veut de la fidélité aux sources
    )
    return response.choices[0].message.content


docs = [
    "Le projet EVARuntime est une gateway d'inférence LLM open source…",
    "Le GPU L40S dispose de 48 Go de VRAM et d'une architecture Ada Lovelace…",
]

answer = simple_rag("Quelle est la quantité de VRAM du GPU utilisé ?", docs)
print(answer)
```

---

## Besoin d'aide ?

| Problème | Démarche recommandée |
|---|---|
| Demande de clé API | Voir [Obtenir une clé API](#1-obtenir-une-clé-api) |
| Clé invalide / révoquée (401) | Vérifier la variable d'environnement ; contacter l'admin |
| Modèle inconnu (404) | Vérifier les IDs disponibles via `GET /v1/models` |
| Quota dépassé (429) | Espacer les requêtes ; demander une augmentation si nécessaire |
| Comportement inattendu | Vérifier les paramètres `temperature` et `system` |
| Intégration avec un outil spécifique | La gateway étant compatible OpenAI, la documentation officielle OpenAI s'applique dans la quasi-totalité des cas |
