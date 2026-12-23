import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  BarChart3,
  UserPlus,
  KeyRound,
  Pencil,
  ShieldAlert,
  Copy,
  Check,
  Trash2,
  Search,
  UserX,
  Plus,
  Loader2,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  formatCompactNumber,
  formatDateTime,
  formatShortDate,
} from "../lib/format";
import { parseUserHash, userHref } from "../lib/userUsage";
import type {
  KeyCreateResponse,
  KeyRecord,
  UserPeriodMetric,
  UserRecord,
} from "../types/api";
import { Badge } from "../components/Badge";
import { Button } from "../components/Button";
import { Field, Input, Textarea } from "../components/Field";
import { Modal } from "../components/Modal";
import { ProgressBar } from "../components/ProgressBar";
import { Switch } from "../components/Switch";
import { UserWorkspace } from "./UserWorkspace";

interface UsersViewProps {
  theme: "dark" | "light";
  refreshTick: number;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

export function UsersView({ theme, refreshTick, onNotify }: UsersViewProps) {
  const [users, setUsers] = useState<UserRecord[]>([]);
  const [metricsByUser, setMetricsByUser] = useState<Record<string, UserPeriodMetric>>({});
  const [query, setQuery] = useState("");
  // Comptes anonymisés (DEC-001) masqués par défaut : conservés en base, visibles à la demande.
  const [showAnon, setShowAnon] = useState(false);
  const [loading, setLoading] = useState(true);
  // « #/users/<nom>?p=7 » : utilisateur et période ouverts, portés par l'URL.
  const [focus, setFocus] = useState(() => parseUserHash(window.location.hash));
  // Incrémenté après une modification du compte : ses statistiques sont relues.
  const [changes, setChanges] = useState(0);

  useEffect(() => {
    const onHash = () => setFocus(parseUserHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // Create/Edit modal
  const [formOpen, setFormOpen] = useState(false);
  const [editingUser, setEditingUser] = useState<UserRecord | null>(null);
  const [fUsername, setFUsername] = useState("");
  const [fEmail, setFEmail] = useState("");
  const [fRpm, setFRpm] = useState("60");
  const [fMonthlyLimit, setFMonthlyLimit] = useState("0");
  const [fNotes, setFNotes] = useState("");
  const [fActive, setFActive] = useState(true);
  const [savingUser, setSavingUser] = useState(false);

  // Keys modal
  const [keysUser, setKeysUser] = useState<UserRecord | null>(null);
  const [keys, setKeys] = useState<KeyRecord[]>([]);
  const [loadingKeys, setLoadingKeys] = useState(false);
  const [newKeyName, setNewKeyName] = useState("");
  const [newKeyExpiry, setNewKeyExpiry] = useState("");
  const [creatingKey, setCreatingKey] = useState(false);
  const [revealedKey, setRevealedKey] = useState<KeyCreateResponse | null>(null);
  const [copiedKey, setCopiedKey] = useState(false);
  const [revokeArmed, setRevokeArmed] = useState<string | null>(null);
  const [revoking, setRevoking] = useState<string | null>(null);

  // Anonymize modal
  const [anonUser, setAnonUser] = useState<UserRecord | null>(null);
  const [anonConfirm, setAnonConfirm] = useState("");
  const [anonymizing, setAnonymizing] = useState(false);

  function loadAll() {
    setLoading(true);
    // Un échec garde la liste affichée (et le dit) au lieu de la vider.
    Promise.all([
      api.listUsers().catch((err) => {
        onNotify("error", err instanceof ApiError ? err.detail : "Liste des utilisateurs indisponible.");
        return null;
      }),
      api.getUserMetrics("30d").catch(() => null),
    ])
      .then(([uList, mList]) => {
        if (uList) setUsers(uList);
        if (mList) {
          const map: Record<string, UserPeriodMetric> = {};
          for (const m of mList) map[m.username] = m;
          setMetricsByUser(map);
        }
      })
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    loadAll();
  }, [refreshTick]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const visible = showAnon ? users : users.filter((u) => !u.anonymized_at);
    if (!q) return visible;
    return visible.filter(
      (u) =>
        u.username.toLowerCase().includes(q) ||
        (u.email ?? "").toLowerCase().includes(q) ||
        (u.notes ?? "").toLowerCase().includes(q)
    );
  }, [users, query, showAnon]);

  const anonCount = useMemo(() => users.filter((u) => u.anonymized_at).length, [users]);

  const activeCount = useMemo(
    () => users.filter((u) => u.is_active && !u.anonymized_at).length,
    [users]
  );

  function openCreate() {
    setEditingUser(null);
    setFUsername("");
    setFEmail("");
    setFRpm("60");
    setFMonthlyLimit("0");
    setFNotes("");
    setFActive(true);
    setFormOpen(true);
  }

  function openEdit(u: UserRecord) {
    setEditingUser(u);
    setFUsername(u.username);
    setFEmail(u.email ?? "");
    setFRpm(String(u.rpm_limit));
    setFMonthlyLimit(String(u.monthly_token_limit));
    setFNotes(u.notes ?? "");
    setFActive(u.is_active);
    setFormOpen(true);
  }

  async function handleSaveUser(e: FormEvent) {
    e.preventDefault();
    const rpm = Number.parseInt(fRpm, 10);
    const monthly = Number.parseInt(fMonthlyLimit, 10);
    if (!Number.isFinite(rpm) || rpm < 1 || rpm > 1000) {
      onNotify("error", "rpm_limit doit être un entier entre 1 et 1000.");
      return;
    }
    if (!Number.isFinite(monthly) || monthly < 0) {
      onNotify("error", "monthly_token_limit doit être un entier ≥ 0 (0 = illimité).");
      return;
    }

    setSavingUser(true);
    try {
      if (editingUser) {
        await api.updateUser(editingUser.username, {
          // null efface la valeur (un champ vidé doit l'être vraiment).
          email: fEmail.trim() || null,
          is_active: fActive,
          rpm_limit: rpm,
          monthly_token_limit: monthly,
          notes: fNotes.trim() || null,
        });
        onNotify("success", `Utilisateur « ${editingUser.username} » mis à jour.`);
      } else {
        const uname = fUsername.trim();
        if (uname.length < 2) {
          onNotify("error", "Le nom d'utilisateur doit contenir au moins 2 caractères.");
          setSavingUser(false);
          return;
        }
        await api.createUser({
          username: uname,
          email: fEmail.trim() || null,
          rpm_limit: rpm,
          monthly_token_limit: monthly,
          notes: fNotes.trim() || null,
        });
        onNotify("success", `Utilisateur « ${uname} » créé.`);
      }
      setFormOpen(false);
      setChanges((n) => n + 1);
      loadAll();
    } catch (err) {
      onNotify(
        "error",
        err instanceof ApiError ? err.detail : "Erreur lors de l'enregistrement."
      );
    } finally {
      setSavingUser(false);
    }
  }

  async function openKeys(u: UserRecord) {
    setKeysUser(u);
    setRevealedKey(null);
    setNewKeyName("");
    setNewKeyExpiry("");
    setLoadingKeys(true);
    try {
      const list = await api.listUserKeys(u.username);
      setKeys(list);
    } catch (err) {
      onNotify(
        "error",
        err instanceof ApiError ? err.detail : "Impossible de lister les clés."
      );
      setKeys([]);
    } finally {
      setLoadingKeys(false);
    }
  }

  async function handleCreateKey(e: FormEvent) {
    e.preventDefault();
    if (!keysUser) return;
    setCreatingKey(true);
    try {
      const created = await api.createUserKey(keysUser.username, {
        name: newKeyName.trim() || null,
        // Fin de la journée choisie (heure locale) : une date seule expirait à 00:00 UTC.
        expires_at: newKeyExpiry.trim()
          ? new Date(`${newKeyExpiry.trim()}T23:59:59`).toISOString()
          : null,
      });
      setRevealedKey(created);
      setNewKeyName("");
      setNewKeyExpiry("");
      const list = await api.listUserKeys(keysUser.username);
      setKeys(list);
      onNotify("success", `Clé API générée (${created.key_prefix}).`);
    } catch (err) {
      onNotify(
        "error",
        err instanceof ApiError ? err.detail : "Erreur lors de la création de la clé."
      );
    } finally {
      setCreatingKey(false);
    }
  }

  // Révocation en deux clics (« Révoquer » puis « Confirmer ») : une clé de
  // production ne se coupe pas sur un clic égaré.
  async function handleRevokeKey(prefix: string) {
    if (!keysUser) return;
    if (revokeArmed !== prefix) {
      setRevokeArmed(prefix);
      return;
    }
    setRevoking(prefix);
    try {
      await api.revokeKey(prefix);
      onNotify("success", `Clé « ${prefix} » révoquée immédiatement.`);
      const list = await api.listUserKeys(keysUser.username);
      setKeys(list);
    } catch (err) {
      onNotify(
        "error",
        err instanceof ApiError ? err.detail : "Échec de la révocation."
      );
    } finally {
      setRevoking(null);
      setRevokeArmed(null);
    }
  }

  async function handleAnonymize() {
    if (!anonUser) return;
    setAnonymizing(true);
    try {
      const res = await api.anonymizeUser(anonUser.username);
      onNotify(
        "success",
        `Utilisateur anonymisé → ${res.anonymized_username} (${res.keys_revoked} clé(s) révoquée(s)).`
      );
      setAnonUser(null);
      setAnonConfirm("");
      // L'ancien nom n'existe plus : la page suit le pseudonyme.
      if (focus?.username === anonUser.username) {
        window.location.replace(userHref(res.anonymized_username, focus.period));
      }
      loadAll();
    } catch (err) {
      onNotify(
        "error",
        err instanceof ApiError ? err.detail : "Échec de l'anonymisation."
      );
    } finally {
      setAnonymizing(false);
    }
  }

  function handleCopyKey() {
    if (!revealedKey) return;
    const fail = () =>
      onNotify("warning", "Copie impossible ici (HTTP non sécurisé ?) : sélectionnez la clé et copiez-la à la main.");
    if (!navigator.clipboard) {
      fail();
      return;
    }
    navigator.clipboard.writeText(revealedKey.api_key).then(() => {
      setCopiedKey(true);
      setTimeout(() => setCopiedKey(false), 1800);
    }, fail);
  }

  const focusUser = focus ? users.find((u) => u.username === focus.username) ?? null : null;

  function closeKeys() {
    setKeysUser(null);
    setRevealedKey(null);
    setRevokeArmed(null);
    setChanges((n) => n + 1);
  }

  return (
    <div className="space-y-4">
      {focus && focusUser ? (
        <UserWorkspace
          key={focusUser.id}
          user={focusUser}
          period={focus.period}
          theme={theme}
          refreshTick={refreshTick + changes}
          onOpenKeys={() => openKeys(focusUser)}
          onEdit={() => openEdit(focusUser)}
          onAnonymize={() => {
            setAnonUser(focusUser);
            setAnonConfirm("");
          }}
          onNotify={onNotify}
        />
      ) : focus && loading ? (
        <div className="py-24 text-center text-xs text-[var(--text-muted)]">Chargement…</div>
      ) : (
      <>
      {focus && users.length > 0 && (
        <div className="rounded-lg border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] px-4 py-2.5 text-xs text-[var(--signal-warn-text)]">
          L&apos;utilisateur « {focus.username} » n&apos;existe pas ou a été anonymisé.
        </div>
      )}
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3 flex-1 min-w-[240px]">
          <div className="relative flex-1 max-w-xs">
            <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Rechercher un utilisateur, email, notes…"
              className="w-full h-8 pl-8 pr-3 text-xs rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-primary)] placeholder:text-[var(--text-faint)] focus:border-[var(--border-focus)] focus:outline-none transition-colors"
            />
          </div>
          <span className="hidden sm:inline font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
            {activeCount} actif(s) / {users.length - anonCount}
          </span>
          {anonCount > 0 && (
            <Switch
              size="sm"
              checked={showAnon}
              onChange={setShowAnon}
              label={`Anonymisés (${anonCount})`}
            />
          )}
        </div>

        <Button variant="primary" size="sm" onClick={openCreate}>
          <UserPlus className="w-3.5 h-3.5" />
          <span>Nouvel utilisateur</span>
        </Button>
      </div>

      {/* Users Table */}
      <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
                <th className="text-left px-4 py-2.5">Utilisateur</th>
                <th className="text-left px-4 py-2.5">Statut</th>
                <th className="text-right px-4 py-2.5">RPM max</th>
                <th className="text-left px-4 py-2.5">Quota (30j)</th>
                <th className="text-right px-4 py-2.5">Requêtes (30j)</th>
                <th className="text-right px-4 py-2.5">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {loading && users.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-[var(--text-muted)]">
                    Chargement des utilisateurs…
                  </td>
                </tr>
              ) : filtered.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-[var(--text-muted)]">
                    Aucun utilisateur trouvé.
                  </td>
                </tr>
              ) : (
                filtered.map((u) => {
                  const isAnon = Boolean(u.anonymized_at);
                  const stats = metricsByUser[u.username];
                  const quotaPct = stats?.quota_used_pct ?? null;
                  const tokens30d = stats?.tokens_30d ?? 0;

                  return (
                    <tr
                      key={u.id}
                      // Confort souris ; au clavier, le nom est un vrai lien.
                      onClick={(e) => {
                        if ((e.target as HTMLElement).closest("a, button")) return;
                        if (window.getSelection()?.toString()) return;
                        window.location.hash = userHref(u.username);
                      }}
                      className={`group cursor-pointer hover:bg-[var(--bg-subtle)] transition-colors ${
                        isAnon ? "opacity-60" : ""
                      }`}
                    >
                      <td className="px-4 py-3">
                        <a
                          href={userHref(u.username)}
                          title={`Voir les statistiques de ${u.username}`}
                          className="font-mono font-semibold text-[var(--text-primary)] underline-offset-2 group-hover:underline"
                        >
                          {u.username}
                        </a>
                        <div className="text-[11px] text-[var(--text-muted)]">
                          {u.email ? `${u.email} · ` : ""}
                          créé le {formatShortDate(u.created_at)}
                        </div>
                        {u.notes && (
                          <div className="text-[11px] text-[var(--text-faint)] truncate max-w-xs mt-0.5">
                            {u.notes}
                          </div>
                        )}
                      </td>

                      <td className="px-4 py-3 whitespace-nowrap">
                        {isAnon ? (
                          <Badge tone="neutral">Anonymisé RGPD</Badge>
                        ) : u.is_active ? (
                          <Badge tone="ok" dot>
                            Actif
                          </Badge>
                        ) : (
                          <Badge tone="warn" dot>
                            Suspendu
                          </Badge>
                        )}
                      </td>

                      <td className="px-4 py-3 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                        {u.rpm_limit}/min
                      </td>

                      <td className="px-4 py-3 min-w-[185px]">
                        <div className="space-y-1.5 max-w-[205px]">
                          <div className="flex items-center justify-between text-[11px] font-mono tabular-nums">
                            <span className="text-[var(--text-primary)]">
                              {formatCompactNumber(tokens30d)}
                            </span>
                            <span className="text-[var(--text-muted)]">
                              {u.monthly_token_limit > 0
                                ? `/ ${formatCompactNumber(u.monthly_token_limit)}`
                                : "∞ illimité"}
                            </span>
                          </div>
                          {quotaPct !== null && (
                            <ProgressBar
                              value={quotaPct}
                              variant={
                                quotaPct >= 95
                                  ? "danger"
                                  : quotaPct >= 75
                                    ? "warn"
                                    : "accent"
                              }
                              size="xs"
                              label={`Quota ${u.username}`}
                            />
                          )}
                        </div>
                      </td>

                      <td className="px-4 py-3 text-right font-mono tabular-nums whitespace-nowrap">
                        <div className="text-[var(--text-primary)]">
                          {formatCompactNumber(stats?.request_count ?? 0)}
                        </div>
                        {stats?.last_request && (
                          <div className="text-[10px] text-[var(--text-muted)]">
                            {formatShortDate(stats.last_request)}
                          </div>
                        )}
                      </td>

                      <td className="px-4 py-3 whitespace-nowrap">
                        <div className="flex items-center justify-end gap-1">
                          <Button
                            variant="secondary"
                            size="xs"
                            onClick={() => {
                              window.location.hash = userHref(u.username);
                            }}
                          >
                            <BarChart3 className="w-3 h-3" />
                            <span>Statistiques</span>
                          </Button>
                          <Button
                            variant="secondary"
                            size="xs"
                            onClick={() => openKeys(u)}
                          >
                            <KeyRound className="w-3 h-3" />
                            <span>Clés</span>
                          </Button>

                          {!isAnon && (
                            <>
                              <Button
                                variant="ghost"
                                size="xs"
                                onClick={() => openEdit(u)}
                                title="Modifier l'utilisateur"
                                aria-label={`Modifier ${u.username}`}
                                className="px-1.5"
                              >
                                <Pencil className="w-3.5 h-3.5" />
                              </Button>
                              <Button
                                variant="danger-ghost"
                                size="xs"
                                onClick={() => {
                                  setAnonUser(u);
                                  setAnonConfirm("");
                                }}
                                title="Anonymiser (RGPD)"
                                aria-label={`Anonymiser ${u.username}`}
                                className="px-1.5"
                              >
                                <UserX className="w-3.5 h-3.5" />
                              </Button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
      </>
      )}

      {/* Create / Edit User Modal */}
      <Modal
        open={formOpen}
        onClose={() => setFormOpen(false)}
        title={
          editingUser ? `Modifier « ${editingUser.username} »` : "Nouvel utilisateur"
        }
        size="md"
        footer={
          <>
            <Button variant="secondary" onClick={() => setFormOpen(false)}>
              Annuler
            </Button>
            <Button
              type="submit"
              form="eva-user-form"
              variant="primary"
              disabled={savingUser}
            >
              {savingUser ? "Enregistrement…" : "Enregistrer"}
            </Button>
          </>
        }
      >
        <form id="eva-user-form" onSubmit={handleSaveUser} className="space-y-4">
          {!editingUser && (
            <Field label="Nom d'utilisateur" required>
              <Input
                mono
                type="text"
                required
                minLength={2}
                maxLength={64}
                value={fUsername}
                onChange={(e) => setFUsername(e.target.value)}
                placeholder="alice.dupont"
              />
            </Field>
          )}

          <Field label="Email (optionnel)">
            <Input
              type="email"
              value={fEmail}
              onChange={(e) => setFEmail(e.target.value)}
              placeholder="alice@organisation.local"
            />
          </Field>

          <div className="grid grid-cols-2 gap-3">
            <Field label="Limite RPM (1–1000)">
              <Input
                mono
                type="number"
                min={1}
                max={1000}
                value={fRpm}
                onChange={(e) => setFRpm(e.target.value)}
              />
            </Field>
            <Field label="Quota tokens / 30j (0 = illimité)">
              <Input
                mono
                type="number"
                min={0}
                step={100000}
                value={fMonthlyLimit}
                onChange={(e) => setFMonthlyLimit(e.target.value)}
              />
            </Field>
          </div>

          <Field label="Notes internes">
            <Textarea
              rows={2}
              maxLength={500}
              value={fNotes}
              onChange={(e) => setFNotes(e.target.value)}
            />
          </Field>

          {editingUser && (
            <div className="pt-2 border-t border-[var(--border-subtle)]">
              <Switch
                checked={fActive}
                onChange={setFActive}
                label="Compte actif"
                description="Autorisé à appeler les routes OpenAI /v1/*."
              />
            </div>
          )}
        </form>
      </Modal>

      {/* API Keys Modal */}
      <Modal
        open={keysUser !== null}
        onClose={closeKeys}
        // Clé brute affichée : elle serait perdue sur un Échap ou un clic à côté.
        dismissible={revealedKey === null}
        title={`Clés API — ${keysUser?.username ?? ""}`}
        subtitle="Stockage SHA-256 uniquement : la clé brute n'est affichée qu'une seule fois."
        size="lg"
      >
        <div className="space-y-4">
          {/* One-time raw key reveal */}
          {revealedKey && (
            <div className="rounded-lg border border-[var(--signal-ok-border)] bg-[var(--signal-ok-soft)] p-3.5 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[var(--signal-ok-text)]">
                  Nouvelle clé API créée — copiez-la maintenant
                </span>
                <Button variant="primary" size="xs" onClick={handleCopyKey}>
                  {copiedKey ? (
                    <>
                      <Check className="w-3 h-3" />
                      <span>Copiée</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Copier</span>
                    </>
                  )}
                </Button>
              </div>
              <div className="p-2.5 rounded-md bg-[var(--bg-terminal)] text-emerald-300 font-mono text-xs break-all select-all border border-white/10">
                {revealedKey.api_key}
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-[11px] text-[var(--text-secondary)]">
                  Cette valeur brute ne pourra plus jamais être récupérée après fermeture.
                </p>
                <Button variant="secondary" size="xs" onClick={() => setRevealedKey(null)}>
                  J&apos;ai copié la clé
                </Button>
              </div>
            </div>
          )}

          {/* Create key form */}
          {keysUser && !keysUser.anonymized_at && (
            <form
              onSubmit={handleCreateKey}
              className="grid grid-cols-1 md:grid-cols-12 gap-2.5 items-end p-3.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)]"
            >
              <Field label="Libellé (optionnel)" className="md:col-span-5">
                <Input
                  type="text"
                  maxLength={64}
                  value={newKeyName}
                  onChange={(e) => setNewKeyName(e.target.value)}
                  placeholder="ex: laptop-dev, ci-runner"
                />
              </Field>
              <Field label="Expiration (optionnel)" className="md:col-span-4">
                <Input
                  mono
                  type="date"
                  value={newKeyExpiry}
                  onChange={(e) => setNewKeyExpiry(e.target.value)}
                />
              </Field>
              <div className="md:col-span-3">
                <Button
                  type="submit"
                  variant="primary"
                  size="sm"
                  disabled={creatingKey}
                  className="w-full"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>Générer</span>
                </Button>
              </div>
            </form>
          )}

          {/* Keys List */}
          <div className="overflow-x-auto rounded-lg border border-[var(--border-subtle)]">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
                  <th className="text-left px-3 py-2">Préfixe</th>
                  <th className="text-left px-3 py-2">Nom</th>
                  <th className="text-left px-3 py-2">Statut</th>
                  <th className="text-left px-3 py-2">Dernier usage</th>
                  <th className="text-left px-3 py-2">Expiration</th>
                  <th className="text-right px-3 py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {loadingKeys ? (
                  <tr>
                    <td
                      colSpan={6}
                      className="px-3 py-6 text-center text-[var(--text-muted)]"
                    >
                      Chargement des clés…
                    </td>
                  </tr>
                ) : keys.length === 0 ? (
                  <tr>
                    <td
                      colSpan={6}
                      className="px-3 py-6 text-center text-[var(--text-muted)]"
                    >
                      Aucune clé API créée pour ce compte.
                    </td>
                  </tr>
                ) : (
                  keys.map((k) => (
                    <tr key={k.id} className="hover:bg-[var(--bg-subtle)]">
                      <td className="px-3 py-2.5 font-mono font-medium text-[var(--text-primary)]">
                        {k.key_prefix}…
                      </td>
                      <td className="px-3 py-2.5 text-[var(--text-secondary)]">
                        {k.name ?? "—"}
                      </td>
                      <td className="px-3 py-2.5">
                        {!k.is_active ? (
                          <Badge tone="neutral">Révoquée</Badge>
                        ) : k.expires_at && new Date(k.expires_at).getTime() < Date.now() ? (
                          <Badge tone="warn">Expirée</Badge>
                        ) : (
                          <Badge tone="ok" dot>
                            Active
                          </Badge>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-[var(--text-muted)]">
                        {formatDateTime(k.last_used)}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-[var(--text-muted)]">
                        {k.expires_at ? formatShortDate(k.expires_at) : "Aucune"}
                      </td>
                      <td className="px-3 py-2.5 text-right">
                        {k.is_active && (
                          <div className="inline-flex items-center gap-1">
                            {revokeArmed === k.key_prefix && revoking === null && (
                              <Button variant="ghost" size="xs" onClick={() => setRevokeArmed(null)}>
                                Annuler
                              </Button>
                            )}
                            <Button
                              variant={revokeArmed === k.key_prefix ? "danger" : "danger-ghost"}
                              size="xs"
                              disabled={revoking !== null}
                              onClick={() => handleRevokeKey(k.key_prefix)}
                            >
                              {revoking === k.key_prefix ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Trash2 className="w-3 h-3" />
                              )}
                              <span>{revokeArmed === k.key_prefix ? "Confirmer" : "Révoquer"}</span>
                            </Button>
                          </div>
                        )}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </Modal>

      {/* RGPD Anonymize Confirmation Modal */}
      <Modal
        open={anonUser !== null}
        onClose={() => setAnonUser(null)}
        dismissible={!anonymizing}
        title={`Anonymiser « ${anonUser?.username ?? ""} » (RGPD — DEC-001)`}
        subtitle="Action irréversible : efface les données personnelles tout en préservant l'audit."
        size="md"
        footer={
          <>
            <Button variant="secondary" disabled={anonymizing} onClick={() => setAnonUser(null)}>
              Annuler
            </Button>
            <Button
              variant="danger"
              disabled={anonymizing || anonConfirm !== anonUser?.username}
              onClick={handleAnonymize}
            >
              {anonymizing ? "Anonymisation…" : "Confirmer l'anonymisation"}
            </Button>
          </>
        }
      >
        <div className="space-y-4 text-xs">
          <div className="flex gap-3 p-3.5 rounded-lg border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] text-[var(--signal-danger-text)]">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
            <div className="space-y-2.5 flex-1">
              <p className="font-medium text-[var(--text-primary)]">
                Opération irréversible — toutes les clés API sont immédiatement révoquées.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                  <div className="font-semibold text-[var(--signal-danger-text)] mb-1">
                    Effacé définitivement
                  </div>
                  <ul className="space-y-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
                    <li>· username → pseudonyme</li>
                    <li>· email</li>
                    <li>· notes</li>
                    <li>· api_keys.name</li>
                  </ul>
                </div>
                <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                  <div className="font-semibold text-[var(--text-primary)] mb-1">
                    Conservé (audit)
                  </div>
                  <ul className="space-y-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
                    <li>· users.id</li>
                    <li>· users.created_at</li>
                    <li>· usage_log (pseudonymisé)</li>
                  </ul>
                </div>
              </div>
            </div>
          </div>

          <Field
            label={`Saisissez « ${anonUser?.username ?? ""} » pour confirmer`}
            required
          >
            <Input
              mono
              type="text"
              value={anonConfirm}
              onChange={(e) => setAnonConfirm(e.target.value)}
              placeholder={anonUser?.username}
            />
          </Field>
        </div>
      </Modal>
    </div>
  );
}
