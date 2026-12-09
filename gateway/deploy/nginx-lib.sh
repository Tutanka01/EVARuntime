#!/usr/bin/env bash
# nginx-lib.sh — déploiement de la configuration nginx (OPS-009).
#
# Sourcé par install.sh et update.sh. Testé par
# gateway/tests/test_nginx_http2_lib.py.
#
# ── Pourquoi la conf livrée ne peut pas décider seule ────────────────────────
# Aucune écriture de HTTP/2 n'est valide sur tout le socle supporté :
#   - « listen … ssl http2 » est DÉPRÉCIÉ depuis nginx 1.25.1 : deux warnings à
#     chaque `nginx -t` et à chaque reload, qui noient les avertissements utiles ;
#   - « http2 on; » n'existe PAS avant 1.25.1 : « unknown directive », nginx
#     refuse de démarrer sur Ubuntu 22.04 LTS (1.18) et 24.04 LTS (1.24).
#
# `deploy/nginx.conf` est donc livrée dans la seule forme valide partout : un
# `listen` nu, sans HTTP/2, avec « http2 on; » commenté. C'est le bon défaut
# pour une copie manuelle, mais ce serait une régression d'en rester là : les
# deux socles supportés perdraient HTTP/2 pour faire taire un avertissement qui
# ne les concerne pas.
#
# Les scripts de déploiement écrivent donc la forme adaptée à la version
# réellement installée. Personne ne perd HTTP/2, et `nginx -t` est silencieux
# sur toute la plage 1.18 → 1.29.

# nginx_installed_version
# Version de nginx sur cet hôte, au format « 1.24.0 ». Vide si indéterminable.
# `nginx -v` écrit sur STDERR, d'où la redirection.
nginx_installed_version() {
    local raw
    raw="$(nginx -v 2>&1)" || return 0
    # « nginx version: nginx/1.24.0 (Ubuntu) » → « 1.24.0 »
    printf '%s\n' "$raw" | sed -n 's|.*nginx/\([0-9][0-9.]*\).*|\1|p' | head -n 1
}

# nginx_supports_http2_directive <version>
# Vrai (0) si la directive « http2 on; » existe, c'est-à-dire nginx >= 1.25.1.
# Une version vide ou non reconnue est traitée comme NON supportée : sur un
# doute, on préfère la forme dépréciée qui démarre partout à la forme moderne
# qui empêche nginx de démarrer.
nginx_supports_http2_directive() {
    local version="$1"
    [[ -n "$version" ]] || return 1
    # sort -V place la plus petite en premier : si 1.25.1 sort avant, alors
    # version >= 1.25.1.
    local oldest
    oldest="$(printf '%s\n%s\n' "$version" "1.25.1" | sort -V | head -n 1)"
    [[ "$oldest" == "1.25.1" ]]
}

# nginx_render_conf <source> <destination>
# Écrit la conf en activant HTTP/2 sous la forme que comprend le nginx local.
# Sans nginx détectable, la source est copiée telle quelle : elle est valide
# partout, simplement sans HTTP/2.
nginx_render_conf() {
    local src="$1" dst="$2"
    local version
    version="$(nginx_installed_version)"

    if nginx_supports_http2_directive "$version"; then
        # nginx >= 1.25.1 : directive moderne, on décommente « http2 on; ».
        sed 's|^\([[:space:]]*\)# http2 on;|\1http2 on;|' "$src" > "$dst"
        NGINX_HTTP2_FORM="http2 on;"
    elif [[ -n "$version" ]]; then
        # nginx < 1.25.1 : forme historique, seule à activer HTTP/2 ici. Elle
        # n'émet aucun avertissement sur ces versions — la dépréciation
        # n'existe qu'à partir de 1.25.1.
        sed -e 's|^\([[:space:]]*\)listen 443 ssl;|\1listen 443 ssl http2;|' \
            -e 's|^\([[:space:]]*\)listen \[::\]:443 ssl;|\1listen [::]:443 ssl http2;|' \
            "$src" > "$dst"
        NGINX_HTTP2_FORM="listen … ssl http2"
    else
        cp "$src" "$dst"
        NGINX_HTTP2_FORM="aucune (HTTP/1.1)"
    fi

    NGINX_DETECTED_VERSION="$version"
}

# ── Vhost opt-in : jamais écrasé, jamais laissé actif s'il est invalide ──────
#
# Un vhost reverse-proxy se personnalise TOUJOURS (server_name, certificats) :
# le réécrire à l'aveugle effaçait le travail de l'exploitant, et l'activer
# sans le valider pouvait empêcher nginx de redémarrer. Ces fonctions tiennent
# une copie de référence de ce que NOUS avons écrit : c'est elle qui prouve
# qu'un vhost présent est à nous et intact.

# Contenus identiques (fichiers texte, comparés sans dépendance externe).
_nginx_same_content() {
    [[ -f "$1" && -f "$2" ]] || return 1
    [[ "$(< "$1")" == "$(< "$2")" ]]
}

# Copie atomique dans le répertoire cible, en 0644.
_nginx_put_file() {
    local src="$1" dst="$2" tmp
    tmp="$(mktemp "$dst.tmp.XXXXXX")" || return 1
    cp "$src" "$tmp" && chmod 644 "$tmp" && mv -f "$tmp" "$dst" || { rm -f "$tmp"; return 1; }
}

# Chemin canonique d'un fichier ou d'un lien symbolique (y compris relatif).
_nginx_resolve_path() {
    local path="$1" dir base target
    if [[ -L "$path" ]]; then
        target="$(readlink "$path")" || return 1
        if [[ "$target" != /* ]]; then
            target="$(dirname "$path")/$target"
        fi
        path="$target"
    fi
    dir="$(cd "$(dirname "$path")" 2>/dev/null && pwd -P)" || return 1
    base="$(basename "$path")"
    printf '%s/%s\n' "$dir" "$base"
}

# nginx_install_site <conf_rendue> <site> <lien_actif> <référence>
#
#   <conf_rendue>  sortie de nginx_render_conf
#   <site>         /etc/nginx/sites-available/llm-gateway
#   <lien_actif>   /etc/nginx/sites-enabled/llm-gateway
#   <référence>    copie de ce que nous avons écrit (/etc/llm-gateway/…)
#
# Retour :
#   0  site à jour et actif, `nginx -t` valide : l'appelant peut recharger ;
#   1  `nginx -t` en échec : sa sortie est affichée sur stderr et NOS
#      changements sont défaits (lien retiré s'il vient d'être créé, version
#      précédente remise, ou site neuf retiré) — aucun site invalide n'est
#      laissé actif par nous ;
#   2  vhost modifié localement (ou d'origine inconnue) : conservé tel quel,
#      la version livrée est écrite à côté, dans <site>.new.
nginx_install_site() {
    local rendered="$1" site="$2" link="$3" reference="$4"
    local previous="" created_link=false created_site=false output

    if [[ -f "$site" && ! -L "$site" ]]; then
        if _nginx_same_content "$site" "$rendered"; then
            # Déjà identique à ce que nous écririons : il est donc à nous.
            _nginx_put_file "$site" "$reference" || return 1
        elif _nginx_same_content "$site" "$reference"; then
            previous="$(mktemp "$reference.previous.XXXXXX")" || return 1
            cp "$site" "$previous"
            _nginx_put_file "$rendered" "$site" || { rm -f "$previous"; return 1; }
            if ! _nginx_put_file "$rendered" "$reference"; then
                _nginx_put_file "$previous" "$site" || true
                rm -f "$previous"
                return 1
            fi
        else
            _nginx_put_file "$rendered" "$site.new" || return 1
            echo "$site a été modifié localement : conservé tel quel." >&2
            echo "Version livrée écrite dans $site.new — comparez : diff -u $site $site.new" >&2
            return 2
        fi
    elif [[ -e "$site" || -L "$site" ]]; then
        echo "$site n'est pas un fichier ordinaire : laissé tel quel, rien n'est activé." >&2
        return 2
    else
        _nginx_put_file "$rendered" "$site" || return 1
        if ! _nginx_put_file "$rendered" "$reference"; then
            rm -f "$site"
            return 1
        fi
        created_site=true
    fi

    if [[ ! -e "$link" && ! -L "$link" ]]; then
        ln -s "$site" "$link"
        created_link=true
    fi

    if output="$(nginx -t 2>&1)"; then
        [[ -z "$previous" ]] || rm -f "$previous"
        return 0
    fi

    printf 'nginx -t a échoué :\n%s\n' "$output" >&2
    if [[ "$created_link" == true ]]; then
        rm -f "$link"
        echo "Site désactivé ($link retiré) : nginx n'est pas laissé sur une configuration invalide." >&2
    fi
    if [[ -n "$previous" ]]; then
        _nginx_put_file "$previous" "$site"
        _nginx_put_file "$previous" "$reference"
        rm -f "$previous"
        echo "Version précédente de $site remise en place." >&2
    elif [[ "$created_site" == true ]]; then
        rm -f "$site" "$reference"
        echo "Site neuf $site retiré suite à l'échec de nginx -t." >&2
    fi
    return 1
}

# nginx_remove_site <site> <lien_actif> <référence>
#
# Retire le vhost SEULEMENT s'il est à nous et intact (identique à la
# référence). Retour : 0 retiré ou absent ; 2 conservé (modifié localement, ou
# installé avant la copie de référence) — signalé sur stderr.
nginx_remove_site() {
    local site="$1" link="$2" reference="$3"
    if [[ -e "$site" || -L "$site" ]]; then
        if [[ -L "$site" || ! -f "$site" ]] || ! _nginx_same_content "$site" "$reference"; then
            echo "$site modifié localement ou d'origine inconnue : conservé (retirez-le à la main)." >&2
            return 2
        fi
    fi
    if [[ -L "$link" ]]; then
        local link_target site_canon link_canon
        link_target="$(readlink "$link" 2>/dev/null || true)"
        site_canon="$(_nginx_resolve_path "$site" 2>/dev/null || true)"
        link_canon="$(_nginx_resolve_path "$link" 2>/dev/null || true)"
        if [[ "$link_target" == "$site" || ( -n "$site_canon" && "$link_canon" == "$site_canon" ) ]]; then
            rm -f "$link"
        fi
    fi
    rm -f "$site" "$site.new" "$reference"
}
