import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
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
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  formatCompactNumber,
  formatDateTime,
  formatShortDate,
} from "../lib/format";
import type {
  KeyCreateResponse,
  KeyRecord,
  UserPeriodMetric,
  UserRecord,
} from "../types/api";
import { Badge } from "../components/Badge";
import { Modal } from "../components/Modal";
import { ProgressBar } from "../components/ProgressBar";

interface UsersViewProps {
  refreshTick: number;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

export function UsersView({ refreshTick, onNotify }: UsersViewProps) {
  const [users, setUsers] = useState<UserRecord[]>([]);
  const [metricsByUser, setMetricsByUser] = useState<Record<string, UserPeriodMetric>>({});
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(true);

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

  // Anonymize modal
  const [anonUser, setAnonUser] = useState<UserRecord | null>(null);
  const [anonConfirm, setAnonConfirm] = useState("");
  const [anonymizing, setAnonymizing] = useState(false);

  function loadAll() {
    setLoading(true);
    Promise.all([
      api.listUsers().catch(() => []),
      api.getUserMetrics("30d").catch(() => []),
    ])
      .then(([uList, mList]) => {
        setUsers(uList);
        const map: Record<string, UserPeriodMetric> = {};
        for (const m of mList) map[m.username] = m;
        setMetricsByUser(map);
      })
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    loadAll();
  }, [refreshTick]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return users;
    return users.filter(
      (u) =>
        u.username.toLowerCase().includes(q) ||
        (u.email ?? "").toLowerCase().includes(q) ||
        (u.notes ?? "").toLowerCase().includes(q)
    );
  }, [users, query]);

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
          email: fEmail.trim() || undefined,
          is_active: fActive,
          rpm_limit: rpm,
          monthly_token_limit: monthly,
          notes: fNotes.trim() || undefined,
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
        expires_at: newKeyExpiry.trim() || null,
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

  async function handleRevokeKey(prefix: string) {
    if (!keysUser) return;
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
    navigator.clipboard?.writeText(revealedKey.api_key).then(() => {
      setCopiedKey(true);
      setTimeout(() => setCopiedKey(false), 1800);
    });
  }

  return (
    <div className="space-y-5">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative flex-1 max-w-sm">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Rechercher un utilisateur, email, notes…"
            className="w-full pl-9 pr-3 py-2 text-xs rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]"
          />
        </div>

        <button
          type="button"
          onClick={openCreate}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white shadow-sm cursor-pointer"
        >
          <UserPlus className="w-4 h-4" />
          <span>Créer un utilisateur</span>
        </button>
      </div>

      {/* Users Table */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-slate-50/90 dark:bg-slate-900/70 text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-200 dark:border-slate-800">
              <tr>
                <th className="text-left px-4 py-3 font-semibold">Utilisateur</th>
                <th className="text-left px-4 py-3 font-semibold">Statut</th>
                <th className="text-right px-4 py-3 font-semibold">RPM Max</th>
                <th className="text-left px-4 py-3 font-semibold">Quota 30j</th>
                <th className="text-right px-4 py-3 font-semibold">Req. (30j)</th>
                <th className="text-right px-4 py-3 font-semibold">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/80">
              {loading && users.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                    Chargement des utilisateurs…
                  </td>
                </tr>
              ) : filtered.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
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
                      className={`hover:bg-slate-50/70 dark:hover:bg-slate-800/30 ${
                        isAnon ? "opacity-60" : ""
                      }`}
                    >
                      <td className="px-4 py-3.5">
                        <div className="font-mono font-semibold text-slate-900 dark:text-white">
                          {u.username}
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {u.email ? `${u.email} • ` : ""}
                          créé le {formatShortDate(u.created_at)}
                        </div>
                        {u.notes && (
                          <div className="text-[11px] text-slate-400 truncate max-w-xs">
                            {u.notes}
                          </div>
                        )}
                      </td>

                      <td className="px-4 py-3.5 whitespace-nowrap">
                        {isAnon ? (
                          <Badge tone="slate">Anonymisé RGPD</Badge>
                        ) : u.is_active ? (
                          <Badge tone="emerald" dot>
                            Actif
                          </Badge>
                        ) : (
                          <Badge tone="amber" dot>
                            Désactivé
                          </Badge>
                        )}
                      </td>

                      <td className="px-4 py-3.5 text-right font-mono tabular-nums">
                        {u.rpm_limit} / min
                      </td>

                      <td className="px-4 py-3.5 min-w-[190px]">
                        <div className="space-y-1 max-w-[210px]">
                          <div className="flex items-center justify-between text-[11px] font-mono">
                            <span>{formatCompactNumber(tokens30d)} tok</span>
                            <span className="text-slate-500">
                              {u.monthly_token_limit > 0
                                ? `/ ${formatCompactNumber(u.monthly_token_limit)}`
                                : "Illimité"}
                            </span>
                          </div>
                          {quotaPct !== null && (
                            <ProgressBar
                              value={quotaPct}
                              variant={
                                quotaPct >= 95
                                  ? "rose"
                                  : quotaPct >= 75
                                    ? "amber"
                                    : "cyan"
                              }
                              size="sm"
                              label={`Quota ${u.username}`}
                            />
                          )}
                        </div>
                      </td>

                      <td className="px-4 py-3.5 text-right font-mono tabular-nums">
                        <div>{formatCompactNumber(stats?.request_count ?? 0)}</div>
                        {stats?.last_request && (
                          <div className="text-[10px] text-slate-500">
                            {formatShortDate(stats.last_request)}
                          </div>
                        )}
                      </td>

                      <td className="px-4 py-3.5">
                        <div className="flex items-center justify-end gap-1.5">
                          <button
                            type="button"
                            onClick={() => openKeys(u)}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-medium border border-cyan-500/30 bg-cyan-500/10 text-cyan-700 dark:text-cyan-300 hover:bg-cyan-500/20 cursor-pointer"
                          >
                            <KeyRound className="w-3 h-3" />
                            <span>Clés</span>
                          </button>

                          {!isAnon && (
                            <>
                              <button
                                type="button"
                                onClick={() => openEdit(u)}
                                title="Modifier l'utilisateur"
                                className="p-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                              >
                                <Pencil className="w-3.5 h-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  setAnonUser(u);
                                  setAnonConfirm("");
                                }}
                                title="Anonymiser (RGPD)"
                                className="p-1.5 rounded-lg border border-rose-500/25 text-rose-600 dark:text-rose-400 hover:bg-rose-500/15 cursor-pointer"
                              >
                                <UserX className="w-3.5 h-3.5" />
                              </button>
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
      </div>

      {/* Create / Edit User Modal */}
      <Modal
        open={formOpen}
        onClose={() => setFormOpen(false)}
        title={
          editingUser
            ? `Modifier « ${editingUser.username} »`
            : "Nouvel utilisateur"
        }
        size="md"
        footer={
          <>
            <button
              type="button"
              onClick={() => setFormOpen(false)}
              className="px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 cursor-pointer"
            >
              Annuler
            </button>
            <button
              type="submit"
              form="eva-user-form"
              disabled={savingUser}
              className="px-4 py-2 text-xs font-semibold rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white cursor-pointer disabled:opacity-50"
            >
              {savingUser ? "Enregistrement…" : "Enregistrer"}
            </button>
          </>
        }
      >
        <form id="eva-user-form" onSubmit={handleSaveUser} className="space-y-4">
          {!editingUser && (
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                Nom d&apos;utilisateur *
              </label>
              <input
                type="text"
                required
                minLength={2}
                maxLength={64}
                value={fUsername}
                onChange={(e) => setFUsername(e.target.value)}
                placeholder="alice.dupont"
                className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
          )}

          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
              Email (optionnel)
            </label>
            <input
              type="email"
              value={fEmail}
              onChange={(e) => setFEmail(e.target.value)}
              placeholder="alice@organisation.local"
              className="w-full px-3 py-2 text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>

          <div className="grid grid-cols-2 gap-3.5">
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                Limite RPM (1–1000)
              </label>
              <input
                type="number"
                min={1}
                max={1000}
                value={fRpm}
                onChange={(e) => setFRpm(e.target.value)}
                className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                Quota tokens / 30j (0 = illimité)
              </label>
              <input
                type="number"
                min={0}
                step={100000}
                value={fMonthlyLimit}
                onChange={(e) => setFMonthlyLimit(e.target.value)}
                className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
              Notes internes
            </label>
            <textarea
              rows={2}
              maxLength={500}
              value={fNotes}
              onChange={(e) => setFNotes(e.target.value)}
              className="w-full px-3 py-2 text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>

          {editingUser && (
            <label className="inline-flex items-center gap-2 text-xs font-medium cursor-pointer">
              <input
                type="checkbox"
                checked={fActive}
                onChange={(e) => setFActive(e.target.checked)}
              />
              <span>Compte actif (autorisé à appeler /v1/*)</span>
            </label>
          )}
        </form>
      </Modal>

      {/* API Keys Modal */}
      <Modal
        open={keysUser !== null}
        onClose={() => {
          setKeysUser(null);
          setRevealedKey(null);
        }}
        title={`Clés API — ${keysUser?.username ?? ""}`}
        subtitle="Les clés sont hachées en SHA-256 côté serveur : la valeur brute n'est affichée qu'une seule fois."
        size="lg"
      >
        <div className="space-y-5">
          {/* One-time raw key reveal */}
          {revealedKey && (
            <div className="p-4 rounded-xl border border-emerald-500/40 bg-emerald-500/10 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-emerald-700 dark:text-emerald-300">
                  Nouvelle clé API créée — copiez-la maintenant !
                </span>
                <button
                  type="button"
                  onClick={handleCopyKey}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white cursor-pointer"
                >
                  {copiedKey ? (
                    <>
                      <Check className="w-3.5 h-3.5" />
                      <span>Copiée</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      <span>Copier la clé</span>
                    </>
                  )}
                </button>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-950 text-emerald-300 font-mono text-xs break-all select-all">
                {revealedKey.api_key}
              </div>
              <p className="text-[11px] text-emerald-800 dark:text-emerald-200/80">
                Cette clé ne pourra plus jamais être récupérée après fermeture de cette fenêtre.
              </p>
            </div>
          )}

          {/* Create key form */}
          {keysUser && !keysUser.anonymized_at && (
            <form
              onSubmit={handleCreateKey}
              className="grid grid-cols-1 md:grid-cols-12 gap-2.5 items-end p-3.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50"
            >
              <div className="md:col-span-5">
                <label className="block text-[11px] font-medium text-slate-500 mb-1">
                  Libellé (optionnel)
                </label>
                <input
                  type="text"
                  maxLength={64}
                  value={newKeyName}
                  onChange={(e) => setNewKeyName(e.target.value)}
                  placeholder="ex: laptop-dev, ci-runner"
                  className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div className="md:col-span-4">
                <label className="block text-[11px] font-medium text-slate-500 mb-1">
                  Expiration (optionnel)
                </label>
                <input
                  type="date"
                  value={newKeyExpiry}
                  onChange={(e) => setNewKeyExpiry(e.target.value)}
                  className="w-full px-3 py-1.5 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                />
              </div>
              <div className="md:col-span-3">
                <button
                  type="submit"
                  disabled={creatingKey}
                  className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white cursor-pointer disabled:opacity-50"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>Générer</span>
                </button>
              </div>
            </form>
          )}

          {/* Keys List */}
          <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 dark:bg-slate-900/70 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="text-left px-3 py-2 font-medium">Préfixe</th>
                  <th className="text-left px-3 py-2 font-medium">Nom</th>
                  <th className="text-left px-3 py-2 font-medium">Statut</th>
                  <th className="text-left px-3 py-2 font-medium">Dernier usage</th>
                  <th className="text-left px-3 py-2 font-medium">Expiration</th>
                  <th className="text-right px-3 py-2 font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/80">
                {loadingKeys ? (
                  <tr>
                    <td colSpan={6} className="px-3 py-6 text-center text-slate-500">
                      Chargement des clés…
                    </td>
                  </tr>
                ) : keys.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="px-3 py-6 text-center text-slate-500">
                      Aucune clé API créée pour ce compte.
                    </td>
                  </tr>
                ) : (
                  keys.map((k) => (
                    <tr key={k.id}>
                      <td className="px-3 py-2.5 font-mono font-semibold">
                        {k.key_prefix}…
                      </td>
                      <td className="px-3 py-2.5 text-slate-600 dark:text-slate-300">
                        {k.name ?? "—"}
                      </td>
                      <td className="px-3 py-2.5">
                        {k.is_active ? (
                          <Badge tone="emerald" dot>
                            Active
                          </Badge>
                        ) : (
                          <Badge tone="slate">Révoquée</Badge>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-slate-500">
                        {formatDateTime(k.last_used)}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-slate-500">
                        {k.expires_at ? formatShortDate(k.expires_at) : "Aucune"}
                      </td>
                      <td className="px-3 py-2.5 text-right">
                        {k.is_active && (
                          <button
                            type="button"
                            onClick={() => handleRevokeKey(k.key_prefix)}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium text-rose-600 dark:text-rose-400 hover:bg-rose-500/15 cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                            <span>Révoquer</span>
                          </button>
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
        title={`Anonymiser « ${anonUser?.username ?? ""} » (RGPD — DEC-001)`}
        subtitle="Action irréversible : droit à l'effacement tout en préservant la cohérence d'audit."
        size="md"
        footer={
          <>
            <button
              type="button"
              onClick={() => setAnonUser(null)}
              className="px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 cursor-pointer"
            >
              Annuler
            </button>
            <button
              type="button"
              disabled={anonymizing || anonConfirm !== anonUser?.username}
              onClick={handleAnonymize}
              className="px-4 py-2 text-xs font-semibold rounded-lg bg-rose-600 hover:bg-rose-500 text-white cursor-pointer disabled:opacity-40"
            >
              {anonymizing ? "Anonymisation…" : "Confirmer l'anonymisation"}
            </button>
          </>
        }
      >
        <div className="space-y-4 text-xs">
          <div className="flex gap-3 p-3.5 rounded-xl border border-rose-500/30 bg-rose-500/10 text-rose-800 dark:text-rose-200">
            <ShieldAlert className="w-5 h-5 shrink-0 text-rose-500" />
            <div className="space-y-2">
              <p className="font-semibold">
                Cette opération est irréversible et révoque immédiatement toutes les clés API.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
                <div className="p-2 rounded-lg bg-white/60 dark:bg-slate-950/60">
                  <div className="font-semibold text-rose-700 dark:text-rose-300 mb-1">
                    Effacé définitivement
                  </div>
                  <ul className="list-disc pl-4 space-y-0.5 font-mono text-[11px]">
                    <li>username → pseudonyme</li>
                    <li>email</li>
                    <li>notes</li>
                    <li>api_keys.name</li>
                  </ul>
                </div>
                <div className="p-2 rounded-lg bg-white/60 dark:bg-slate-950/60">
                  <div className="font-semibold text-slate-700 dark:text-slate-200 mb-1">
                    Conservé (audit / billing)
                  </div>
                  <ul className="list-disc pl-4 space-y-0.5 font-mono text-[11px]">
                    <li>users.id</li>
                    <li>users.created_at</li>
                    <li>usage_log (pseudonymisé)</li>
                  </ul>
                </div>
              </div>
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
              Saisissez <code className="font-mono font-bold">{anonUser?.username}</code> pour
              confirmer :
            </label>
            <input
              type="text"
              value={anonConfirm}
              onChange={(e) => setAnonConfirm(e.target.value)}
              placeholder={anonUser?.username}
              className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
          </div>
        </div>
      </Modal>
    </div>
  );
}
