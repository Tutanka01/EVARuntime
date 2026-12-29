/**
 * Discussion sans mémoire : la conversation ne vit que dans `turns`. La clé
 * disparaît avec l'onglet, sauf si la personne demande à rester connectée.
 */
import { render } from "./markdown.js";
import { createScene } from "./scene.js";
import { decimal, duration, measure } from "./stats.js";

const $ = (id) => document.getElementById(id);
const body = document.body;
const log = $("log");
const ask = $("ask");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const touch = matchMedia("(pointer: coarse)");
const number = new Intl.NumberFormat("fr-FR");

const store = {
  get: (name) => { try { return sessionStorage.getItem(name) ?? localStorage.getItem(name); } catch { return null; } },
  set: (name, value) => {
    try {
      for (const place of [sessionStorage, localStorage]) place.removeItem(name);
      if (value !== null) ($("keep").checked ? localStorage : sessionStorage).setItem(name, value);
    } catch { /* stockage refusé */ }
  },
};

let key = store.get("eva_key");
try { $("keep").checked = localStorage.getItem("eva_key") !== null; } catch { /* stockage refusé */ }
let account = null;
let model = store.get("eva_model");
let turns = [];
let running = null; // { turn, abort }
let following = false;

// ── Éléments ─────────────────────────────────────────────────────────────────

const SVG = "http://www.w3.org/2000/svg";

function icon(name) {
  const svg = document.createElementNS(SVG, "svg");
  const use = document.createElementNS(SVG, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

const setIcon = (node, name) => node.querySelector("use").setAttribute("href", `#i-${name}`);

function make(tag, className, text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

function button(label, onClick) {
  const node = make("button", "", label);
  node.type = "button";
  node.addEventListener("click", onClick);
  return node;
}

function iconButton(name, label, onClick) {
  const node = button("", onClick);
  node.className = "icon";
  node.title = label;
  node.setAttribute("aria-label", label);
  node.append(icon(name));
  return node;
}

// ── API ──────────────────────────────────────────────────────────────────────

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

const FALLBACK = {
  401: "Cette clé est refusée. Vérifiez-la ou demandez-en une nouvelle.",
  413: "Ce message est trop long pour le service.",
  429: "Trop de messages à la fois. Attendez une minute, puis réessayez.",
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
  });
  if (response.ok) return response;
  // nginx répond en HTML : seul le JSON de la gateway porte un message lisible.
  const detail = await response.json().catch(() => null);
  throw new ApiError(
    response.status,
    detail?.error?.message ?? FALLBACK[response.status] ?? "Le service ne répond pas. Réessayez dans un instant.",
  );
}

const getJson = async (path) => (await api(path)).json();
const explain = (error) =>
  error instanceof ApiError ? error.message : "Connexion perdue. Vérifiez votre réseau, puis réessayez.";

// ── Vues ─────────────────────────────────────────────────────────────────────

const root = document.documentElement;
const system = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => (root.dataset.theme ?? (system.matches ? "dark" : "light")) === "dark";
const scene = createScene($("scene"), isDark);

function showTheme() {
  const label = isDark() ? "Passer au thème clair" : "Passer au thème sombre";
  setIcon($("theme"), isDark() ? "sun" : "moon");
  $("theme").title = label;
  $("theme").setAttribute("aria-label", label);
  for (const meta of document.querySelectorAll("[name=theme-color]")) meta.content = isDark() ? "#1f1f1f" : "#ffffff";
  scene?.wake();
}

$("theme").addEventListener("click", () => {
  const theme = isDark() ? "light" : "dark";
  // Revenir au thème du système efface le choix : la page le suit de nouveau.
  const same = theme === (system.matches ? "dark" : "light");
  try { same ? localStorage.removeItem("eva_theme") : localStorage.setItem("eva_theme", theme); } catch { /* stockage refusé */ }
  const apply = () => {
    if (same) delete root.dataset.theme;
    else root.dataset.theme = theme;
    showTheme();
  };
  document.startViewTransition ? document.startViewTransition(apply) : apply();
});
system.addEventListener("change", showTheme);
showTheme();

function show(view) {
  const before = body.dataset.view;
  body.dataset.view = view;
  if (view === "chat") scene?.stop();
  else if (before === "boot" || before === "chat") scene?.start();
  resize();
  if (view === "key") $("key").focus();
  else if (!touch.matches) ask.focus({ preventScroll: true });
}

function resize() {
  ask.style.height = "auto";
  ask.style.height = `${ask.scrollHeight}px`;
}

const say = (text) => { $("live").textContent = text; };

async function enter() {
  account = await getJson("/v1/me");
  const { data } = await getJson("/v1/models");
  const usable = data.filter((m) => m.capabilities.includes("text_generation"));
  if (!usable.some((m) => m.id === model)) model = usable[0]?.id ?? null;
  $("models").replaceChildren(...usable.map((m) => {
    const label = make("label");
    const input = Object.assign(document.createElement("input"), {
      type: "radio", name: "model", value: m.id, checked: m.id === model,
    });
    input.addEventListener("change", () => pick(m.id));
    label.addEventListener("click", (event) => { if (event.detail) $("models").hidePopover(); });
    const name = make("span", "name", m.id);
    name.translate = false;
    label.append(input, name, make("span", "about", m.description), icon("check"));
    return label;
  }));
  pick(model);
  showAccount();
  store.set("eva_key", key);
  show(turns.length ? "chat" : "home");
}

function pick(id) {
  model = id;
  store.set("eva_model", id);
  $("model-name").textContent = id ?? "Aucun modèle disponible";
  $("model-open").disabled = id === null;
}

function signOut(reason) {
  key = null;
  store.set("eva_key", null);
  $("key").value = "";
  if (reason) note(reason, true);
  show("key");
}

function note(text, bad = false) {
  $("key-note").textContent = text;
  $("key-note").classList.toggle("bad", bad);
  $("key").setAttribute("aria-invalid", bad);
}

let checking = false;
$("signin").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (checking) return;
  key = $("key").value.trim();
  // Un en-tête HTTP ne porte que de l'ASCII : fetch lèverait une erreur obscure.
  if (!/^[\x21-\x7e]+$/.test(key)) return note(FALLBACK[401], true);
  checking = true;
  note("Vérification…");
  try {
    await enter();
    $("key").value = "";
  } catch (error) {
    note(explain(error), true);
    $("key").select();
  } finally {
    checking = false;
  }
});

// ── Compte ───────────────────────────────────────────────────────────────────

function showAccount() {
  const { username, used_30d: used, monthly_token_limit: limit, rpm_limit: rpm } = account;
  const low = limit > 0 && used >= 0.8 * limit;
  $("who").textContent = username;
  for (const node of document.querySelectorAll(".avatar")) node.textContent = username.slice(0, 1).toUpperCase();
  $("quota").hidden = !limit;
  $("quota").max = limit || 1;
  $("quota").value = used;
  $("used").textContent = limit ? `${Math.min(Math.floor((100 * used) / limit), 100)} %` : number.format(used);
  $("used").closest(".usage").classList.toggle("low", low);
  $("left").textContent = limit
    ? `${number.format(Math.max(limit - used, 0))} restants sur ${number.format(limit)}`
    : "Sans plafond";
  $("limits").textContent = rpm ? `Jusqu’à ${number.format(rpm)} messages par minute` : "";
  $("hint").textContent = low
    ? `Il vous reste ${number.format(Math.max(limit - used, 0))} tokens sur ${number.format(limit)}.`
    : "Vos messages ne sont pas conservés. Fermez l’onglet, la conversation disparaît.";
  $("hint").classList.toggle("bad", low);
  $("snippet").textContent = [
    "from openai import OpenAI", "",
    "client = OpenAI(", `    base_url="${location.origin}/v1",`, '    api_key="VOTRE_CLÉ",', ")",
    "r = client.chat.completions.create(",
    `    model="${model ?? "MODEL_ID"}",`,
    "    messages=[{", '        "role": "user",', '        "content": "Bonjour",', "    }],",
    ")",
    "print(r.choices[0].message.content)",
  ].join("\n");
}

async function refreshAccount() {
  try {
    account = await getJson("/v1/me");
    showAccount();
  } catch { /* information secondaire : la dernière valeur reste affichée */ }
}

$("account").addEventListener("beforetoggle", (event) => { if (event.newState === "open") { showAccount(); refreshAccount(); } });
$("signout").addEventListener("click", () => {
  stop();
  turns = [];
  log.replaceChildren();
  ask.value = "";
  $("toast").hidePopover();
  $("account").hidePopover();
  signOut();
  note("Vous êtes déconnecté. Collez une clé pour revenir.");
});

// ── Conversation ─────────────────────────────────────────────────────────────

function addTurn(question) {
  const node = make("article", "turn");
  const title = make("h2", "", question);
  const wait = make("div", "wait");
  wait.append(make("i"), make("span"));
  const thinking = make("details", "thinking");
  const summary = make("summary");
  summary.append(make("span"), icon("chevron"));
  thinking.append(summary, make("div"));
  const turn = {
    question, node, wait, thinking, thinkingLabel: summary.firstChild,
    answer: make("div", "answer"), foot: make("div", "foot"),
    text: "", thought: "", shown: 0, frame: 0,
  };
  node.append(title, wait, thinking, turn.answer, turn.foot);
  if (question.length > 600) {
    title.classList.add("clamped");
    const more = button("Tout afficher", () => { title.classList.remove("clamped"); more.remove(); });
    more.className = "more";
    title.after(more);
  }
  log.append(node);
  turns.push(turn);
  return turn;
}

/** Une image par rafraîchissement d'écran, quel que soit le rythme des tokens. */
function schedule(turn) {
  turn.frame ||= requestAnimationFrame(() => {
    turn.frame = 0;
    const left = turn.text.length - turn.shown;
    turn.shown += reduced.matches ? left : Math.ceil(left / 6);
    // Ne pas couper un emoji en deux.
    if (/[\ud800-\udbff]/.test(turn.text[turn.shown - 1] ?? "")) turn.shown++;
    if (turn.thought) turn.thinking.lastChild.textContent = turn.thought;
    render(turn.answer, turn.text.slice(0, turn.shown));
    if (following) scrollTo({ top: document.documentElement.scrollHeight });
    if (turn.shown < turn.text.length) schedule(turn);
    else if (turn.over) turn.node.dataset.state = "done";
  });
}

const seconds = (since) => Math.max(1, Math.round((performance.now() - since) / 1000));

/** Dit pourquoi rien n'arrive : le premier appel réveille parfois un modèle endormi. */
function watchWait(turn) {
  const since = performance.now();
  const label = turn.wait.lastChild;
  label.textContent = "";
  let queue = "";
  const timer = setInterval(async () => {
    const elapsed = seconds(since);
    if (elapsed < 3) return;
    label.textContent = queue
      ? `${queue} ${elapsed} s`
      : `Le modèle se prépare. S’il dormait, comptez une à deux minutes. ${elapsed} s`;
    if (elapsed % 5 === 0) {
      const { status, waiters } = await getJson("/v1/capacity").catch(() => ({}));
      queue = status === "waiting" || status === "full"
        ? `Le service est chargé, ${waiters > 1 ? `${waiters} demandes attendent` : "votre demande attend"} une place.`
        : "";
    }
  }, 1000);
  return () => clearInterval(timer);
}

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      const lines = (buffer + (done ? "" : value)).split("\n");
      buffer = done ? "" : lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (!data) continue;
        if (data === "[DONE]") return;
        let parsed;
        try { parsed = JSON.parse(data); } catch {
          throw new ApiError(0, "La réponse s’est interrompue en route.");
        }
        yield parsed;
      }
      if (done) return;
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

async function run(turn) {
  const abort = new AbortController();
  const current = (running = { turn, abort });
  // Une question restée sans réponse est exclue : certains modèles refusent deux
  // messages « user » de suite.
  const messages = turns.slice(0, turns.indexOf(turn)).filter((t) => t.text)
    .flatMap((t) => [{ role: "user", content: t.question }, { role: "assistant", content: t.text }]);
  messages.push({ role: "user", content: turn.question });

  Object.assign(turn, { text: "", thought: "", shown: 0, over: false });
  render(turn.answer, "");
  turn.foot.replaceChildren();
  turn.thinking.open = false;
  turn.thinking.classList.remove("on");
  turn.node.dataset.state = "wait";
  turn.model = model;
  setBusy(true);
  say("Réponse en cours");
  const endWait = watchWait(turn);
  const marks = { sent: performance.now(), first: 0, wrote: 0 };
  let thinkingSince = 0;
  let finish = null;
  let problem = "";

  try {
    const response = await api("/v1/chat/completions", {
      method: "POST",
      signal: abort.signal,
      body: JSON.stringify({ model, messages, stream: true }),
    });
    for await (const event of events(response)) {
      if (event.error) throw new ApiError(0, event.error.message);
      // Posés sur le dernier événement, qui n'a pas de `choices`.
      marks.usage = event.usage ?? marks.usage;
      marks.timings = event.timings ?? marks.timings;
      const choice = event.choices?.[0];
      if (!choice) continue;
      finish = choice.finish_reason ?? finish;
      const { content, reasoning_content: thought } = choice.delta ?? {};
      if (thought || content) marks.first ||= performance.now();
      if (content) marks.wrote ||= performance.now();
      if (thought) {
        thinkingSince ||= performance.now();
        turn.thought += thought;
        turn.thinking.classList.add("on");
        turn.thinkingLabel.textContent = `Réfléchit depuis ${seconds(thinkingSince)} s`;
      }
      if (content) {
        if (!turn.text && thinkingSince) turn.thinkingLabel.textContent = `A réfléchi ${seconds(thinkingSince)} s`;
        turn.text += content;
      }
      if (thought || content) {
        endWait();
        turn.node.dataset.state = turn.text ? "write" : "think";
        schedule(turn);
      }
    }
    if (!finish) problem = "La réponse s’est interrompue en route.";
    else if (finish === "length") problem = "Réponse coupée : la longueur maximale est atteinte.";
    else if (!turn.text) problem = "Le modèle n’a rien répondu.";
  } catch (error) {
    if (abort.signal.aborted) problem = "Réponse arrêtée.";
    else {
      problem = explain(error);
      if (error.status === 401) signOut(problem);
    }
  } finally {
    marks.end = performance.now();
    endWait();
    if (thinkingSince && !turn.text) turn.thinkingLabel.textContent = `A réfléchi ${seconds(thinkingSince)} s`;
    turn.over = true; // l'état « done » attend que tout le texte reçu soit écrit
    schedule(turn);
    if (running === current) {
      running = null;
      setBusy(false);
      say(problem || "Réponse terminée");
      if (document.hidden) document.title = problem ? "Réponse interrompue" : "Réponse prête";
    }
    finishTurn(turn, problem, marks);
    refreshAccount();
  }
}

/** La vitesse en clair ; une carte donne le détail, à la demande. */
function addStats(turn, marks) {
  const { total, speed, phases, generated, read, cached } = measure(marks);
  const card = make("section", "stats");
  card.popover = "auto";
  card.setAttribute("aria-label", "Mesures de la réponse");

  const name = make("p", "", turn.model);
  name.translate = false;
  const head = make("p", "head");
  const [value, unit] = speed ? [decimal.format(speed), "tokens par seconde"] : [duration(total), "au total"];
  head.append(make("strong", "", value), make("span", "", unit));
  if (speed) head.append(make("span", "total", `en ${duration(total)}`));

  const bar = make("div", "bar");
  const list = make("dl");
  for (const phase of phases) {
    const part = make("i", phase.name);
    part.style.flexGrow = phase.ms;
    bar.append(part);
    const item = make("div", phase.name);
    item.append(make("dt", "", phase.label), make("dd", "", duration(phase.ms)));
    list.append(item);
  }
  card.append(name, head, bar, list);
  if (generated !== null) {
    const reused = cached ? `, dont ${number.format(cached)} déjà en mémoire` : "";
    card.append(make("p", "tokens", `${number.format(generated)} tokens écrits, ${number.format(read)} lus${reused}.`));
  }

  const open = make("button");
  open.type = "button";
  open.className = "speed";
  open.title = "Mesures de la réponse";
  open.popoverTargetElement = card;
  open.append(icon("speed"), speed ? `${decimal.format(speed)} tokens/s` : duration(total));
  turn.foot.append(open, card);
}

function finishTurn(turn, problem, marks) {
  if (problem) turn.foot.append(make("p", "problem", problem));
  const retry = () => { if (!running) run(turn); };
  const again = turn.text ? iconButton("again", "Refaire la réponse", retry) : button("Réessayer", retry);
  again.classList.add("again");
  if (turn.text) turn.foot.append(iconButton("copy", "Copier la réponse", (event) => copy(turn.text, event.currentTarget)));
  else again.classList.add("retry");
  turn.foot.append(again);
  if (marks.first) addStats(turn, marks);
}

function setBusy(busy) {
  const send = $("send");
  setIcon(send, busy ? "stop" : "up");
  send.classList.toggle("busy", busy);
  send.setAttribute("aria-label", busy ? "Arrêter" : "Envoyer");
  document.title = busy ? "En cours · EVA" : "EVA";
  if (!busy) following = false;
}

const stop = () => running?.abort.abort();

$("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (running) return stop();
  const question = ask.value.trim();
  if (!question || !model) return ask.focus();
  $("toast").hidePopover();
  const first = !turns.length;
  let turn;
  const place = () => {
    turn = addTurn(question);
    ask.value = "";
    show("chat");
  };
  // Le champ glisse du centre vers le bas : une fois par conversation.
  if (first && document.startViewTransition && !reduced.matches) {
    await document.startViewTransition(place).updateCallbackDone;
  } else place();
  turn.node.scrollIntoView({ behavior: first || reduced.matches ? "auto" : "smooth", block: "start" });
  run(turn);
});

for (const field of document.querySelectorAll(".field")) {
  field.addEventListener("click", (event) => { if (event.target === field) field.firstElementChild.focus(); });
}
ask.addEventListener("input", resize);
ask.addEventListener("keydown", (event) => {
  // Sur mobile, Entrée va à la ligne ; pendant une saisie IME, elle valide le mot.
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || touch.matches) return;
  event.preventDefault();
  if (!running) $("composer").requestSubmit();
});

$("erase").addEventListener("click", () => {
  stop();
  const kept = turns;
  const nodes = [...log.children];
  turns = [];
  log.replaceChildren();
  show("home");
  scrollTo({ top: 0 });
  toast("Conversation effacée.", () => {
    turns = kept;
    log.replaceChildren(...nodes);
    show("chat");
    turns.at(-1).node.scrollIntoView();
  });
});

let toastTimer;
function toast(text, undo) {
  const node = $("toast");
  node.firstElementChild.textContent = text;
  node.lastElementChild.onclick = () => { node.hidePopover(); undo(); };
  node.showPopover();
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.hidePopover(), 8000);
}

async function copy(text, from) {
  const show = (label, name) => (from.matches(".icon") ? setIcon(from, name) : (from.textContent = label));
  try {
    await navigator.clipboard.writeText(text);
    show("Copié", "check");
    say("Copié");
    setTimeout(() => show("Copier", "copy"), 1600);
  } catch {
    say("Copie refusée par le navigateur");
  }
}

log.addEventListener("click", (event) => {
  const from = event.target.closest("[data-copy]");
  if (from) copy(from.closest(".code").querySelector("code").textContent, from);
});
$("copy-snippet").addEventListener("click", (event) => copy($("snippet").textContent, event.currentTarget));

// ── Défilement : le texte ne bouge jamais seul, sauf si on le demande ────────

const toEnd = $("to-end");
function checkEnd() {
  const last = turns.at(-1)?.node.lastElementChild.getBoundingClientRect();
  toEnd.hidden = !last || following || last.top < $("composer").getBoundingClientRect().top + 24;
}
addEventListener("scroll", checkEnd, { passive: true });
new ResizeObserver(checkEnd).observe(log);
toEnd.addEventListener("click", () => {
  following = Boolean(running);
  scrollTo({ top: document.documentElement.scrollHeight, behavior: reduced.matches ? "auto" : "smooth" });
});
for (const type of ["wheel", "touchmove"]) addEventListener(type, () => { following = false; }, { passive: true });

// ── Clavier et cycle de vie ──────────────────────────────────────────────────

addEventListener("keydown", (event) => {
  if (event.key === "Escape" && running && !document.querySelector("[popover]:not(#toast):popover-open")) return stop();
  // Taper n'importe où écrit dans le champ.
  if (event.key.length !== 1 || event.key === " " || event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.target.closest("input, textarea, [popover]") || !["home", "chat"].includes(body.dataset.view)) return;
  ask.focus({ preventScroll: true });
});
let sceneResize;
addEventListener("resize", () => {
  resize();
  if (body.dataset.view === "chat") return;
  clearTimeout(sceneResize);
  sceneResize = setTimeout(() => { if (body.dataset.view !== "chat") scene?.start(false); }, 100);
});
document.addEventListener("visibilitychange", () => { if (!document.hidden && !running) document.title = "EVA"; });
// Rien n'est sauvegardé : un rechargement accidentel perdrait la conversation.
addEventListener("beforeunload", (event) => { if (turns.length) event.preventDefault(); });

setBusy(false);
if (key) enter().catch((error) => {
  if (error.status === 401) return signOut(explain(error));
  // Service injoignable : la clé reste bonne, Entrée suffit pour réessayer.
  $("key").value = key;
  note(explain(error), true);
  show("key");
});
else show("key");
