import { useEffect, useState, type FormEvent } from "react";
import {
  ShieldAlert,
  Copy,
  Check,
  Trash2,
  Plus,
  Loader2,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  formatDateTime,
  formatShortDate,
  toEpoch,
} from "../lib/format";
import { insights, useInsight } from "../lib/insights";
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
import { Switch } from "../components/Switch";
import { UserList } from "./user/UserList";
import { UserWorkspace } from "./UserWorkspace";

interface UsersViewProps {
  theme?: "dark" | "light";
  refreshTick: number;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

export function UsersView({ refreshTick, onNotify }: UsersViewProps) {
  const [users, setUsers] = useState<UserRecord[]>([]);
  const [month, setMonth] = useState<UserPeriodMetric[]>([]);
  const [week, setWeek] = useState<UserPeriodMetric[]>([]);
  const [metricsFailed, setMetricsFailed] = useState(false);
  const [loading, setLoading] = useState(true);
  // « #/users/<nom>?p=7 » : utilisateur et période ouverts, portés par l'URL.
  const [focus, setFocus] = useState(() => parseUserHash(window.location.hash));
  // Incrémenté après une modification du compte : ses statistiques sont relues.
  const [changes, setChanges] = useState(0);
  // La fiche d'un compte lit ses propres clés et quotas.
  const posture = useInsight((s) => insights.posture(s), [refreshTick, changes], { enabled: focus === null });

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
      api.getUserMetrics("7d").catch(() => null),
    ])
      .then(([uList, m30, m7]) => {
        if (uList) setUsers(uList);
        // Les deux fenêtres vont ensemble : la tendance compare l'une à l'autre.
        if (m30 && m7) {
          setMonth(m30);
          setWeek(m7);
        }
        setMetricsFailed(m30 === null || m7 === null);
      })
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    loadAll();
  }, [refreshTick]);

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
        window.location.replace(userHref(res.anonymized_username, focus.period, focus.tab));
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
          tab={focus.tab}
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
      <UserList
        users={users}
        month={month}
        week={week}
        posture={posture.data}
        loading={loading}
        error={metricsFailed || posture.error ? "Une partie des chiffres n'a pas pu être lue : consommation, quotas ou clés peuvent manquer." : null}
        onCreate={openCreate}
        onOpenKeys={openKeys}
        onEdit={openEdit}
        onAnonymize={(u) => {
          setAnonUser(u);
          setAnonConfirm("");
        }}
      />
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
                  keys.map((k) => {
                    const expiresAt = toEpoch(k.expires_at);
                    return (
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
                        ) : expiresAt !== null && expiresAt < Date.now() ? (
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
                    );
                  })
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
