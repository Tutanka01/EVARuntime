/**
 * Markdown → DOM, pour du texte NON FIABLE (la réponse d'un modèle).
 *
 * Aucune chaîne n'est jamais interprétée comme du HTML : on découpe, puis on
 * crée des nœuds avec `textContent`. Une balise écrite par le modèle s'affiche
 * telle quelle. Seuls les liens http(s) sont cliquables ; une image devient un
 * lien, sinon l'afficher enverrait une requête à un tiers.
 *
 * shortcut: LaTeX affiché en source, ajouter un moteur si les utilisateurs le demandent.
 */

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([^\s`]*)/;
const HEADING = /^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^ {0,3}([-*_])(\s*\1){2,}\s*$/;
const QUOTE = /^ {0,3}> ?/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+|$)/;
const TABLE_RULE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

const indentOf = (line) => line.length - line.trimStart().length;
const isTable = (lines, i) =>
  lines[i].includes("|") && (lines[i + 1] ?? "").includes("-") && TABLE_RULE.test(lines[i + 1]);
const startsBlock = (lines, i) =>
  FENCE.test(lines[i]) || HEADING.test(lines[i]) || RULE.test(lines[i]) || QUOTE.test(lines[i]) ||
  /^\s*([-*+]|1[.)])\s+\S/.test(lines[i]) || isTable(lines, i);

/** Fin (exclue) d'un bloc de code ouvert en `i` ; un bloc non fermé va jusqu'au bout. */
function fenceEnd(lines, i) {
  const [, fence] = FENCE.exec(lines[i].trimStart());
  const close = new RegExp(`^\\s*${fence[0]}{${fence.length},}\\s*$`);
  let end = i + 1;
  while (end < lines.length && !close.test(lines[end])) end++;
  return end;
}

/** Découpe un texte en blocs. `raw` identifie un bloc inchangé d'un rendu à l'autre. */
export function splitBlocks(text) {
  const lines = text.split("\n");
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const start = i;
    let block;
    if (FENCE.test(line)) {
      const end = fenceEnd(lines, i);
      block = { type: "code", lang: FENCE.exec(line)[2], text: lines.slice(i + 1, end).join("\n") };
      i = end + 1;
    } else if (HEADING.test(line)) {
      const [, marks, content] = HEADING.exec(line);
      block = { type: "heading", level: marks.length, text: content };
      i++;
    } else if (RULE.test(line)) {
      block = { type: "rule" };
      i++;
    } else if (QUOTE.test(line)) {
      while (i < lines.length && QUOTE.test(lines[i])) i++;
      block = { type: "quote", text: lines.slice(start, i).map((l) => l.replace(QUOTE, "")).join("\n") };
    } else if (isTable(lines, i)) {
      while (i < lines.length && lines[i].includes("|")) i++;
      block = { type: "table", rows: [lines[start], ...lines.slice(start + 2, i)].map(splitRow) };
    } else if (ITEM.test(line)) {
      block = readList(lines, i);
      i = block.end;
    } else {
      do i++; while (i < lines.length && lines[i].trim() && !startsBlock(lines, i));
      block = { type: "paragraph", text: lines.slice(start, i).join("\n") };
    }
    blocks.push({ ...block, raw: lines.slice(start, i).join("\n") });
  }
  return blocks;
}

function readList(lines, start) {
  const base = indentOf(lines[start]);
  const ordered = /\d/.test(ITEM.exec(lines[start])[2]);
  const items = [];
  let i = start;
  while (i < lines.length) {
    const line = lines[i];
    const item = ITEM.exec(line);
    // Deux espaces de retrait suffisent à imbriquer : les modèles n'en mettent souvent pas plus.
    if (item && item[1].length < base + 2) {
      if (/\d/.test(item[2]) !== ordered || RULE.test(line)) break;
      items.push([line.slice(item[0].length)]);
      i++;
    } else if (!line.trim()) {
      const next = lines[i + 1];
      if (next === undefined || !(indentOf(next) >= base + 2 && next.trim()) && !ITEM.test(next)) break;
      items.at(-1).push("");
      i++;
    } else if (indentOf(line) < base + 2 && startsBlock(lines, i)) {
      break;
    } else if (FENCE.test(line.trimStart())) {
      const end = Math.min(fenceEnd(lines, i) + 1, lines.length);
      const pad = indentOf(line);
      for (; i < end; i++) items.at(-1).push(lines[i].slice(Math.min(pad, indentOf(lines[i]))));
    } else {
      items.at(-1).push(line.slice(Math.min(base + 2, indentOf(line))));
      i++;
    }
  }
  return {
    type: "list",
    ordered,
    first: ordered ? parseInt(lines[start], 10) : 1,
    items: items.map((item) => item.join("\n")),
    end: i,
  };
}

const splitRow = (line) =>
  line.trim().replace(/^\||(?<!\\)\|$/g, "").split(/(?<!\\)\|/).map((cell) => cell.trim().replaceAll("\\|", "|"));

const INLINE = new RegExp(
  [
    /(?<ticks>`+)(?<code>.+?)\k<ticks>(?!`)/,
    /\\(?<escaped>[*_`~#|>\\-])/,
    /\*\*(?=\S)(?<strong>.+?)(?<=\S)\*\*/,
    /(?<![\w_])__(?=\S)(?<strong2>.+?)(?<=\S)__(?!\w)/,
    /\*(?=[^\s*])(?<em>.+?)(?<=[^\s*])\*(?!\*)/,
    /(?<!\w)_(?=[^\s_])(?<em2>.+?)(?<=[^\s_])_(?!\w)/,
    /~~(?=\S)(?<del>.+?)(?<=\S)~~/,
    /!?\[(?<label>[^\]]*)\]\((?<href>https?:\/\/[^\s)]+)[^)]*\)/,
    /(?<br><br\s*\/?>)/,
    /(?<url>https?:\/\/[^\s<>"'`)\]]*[^\s<>"'`)\].,;:!?])/,
  ].map((part) => part.source).join("|"),
  "gs",
);

/** Texte en ligne → liste de chaînes et de `{ tag, children, href? }`. */
export function parseInline(text) {
  const out = [];
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    if (match.index > last) out.push(text.slice(last, match.index));
    last = match.index + match[0].length;
    const g = match.groups;
    const strong = g.strong ?? g.strong2;
    const em = g.em ?? g.em2;
    if (g.code !== undefined) out.push({ tag: "code", children: [g.code.replace(/^ (.+) $/, "$1")] });
    else if (g.escaped) out.push(g.escaped);
    else if (strong) out.push({ tag: "strong", children: parseInline(strong) });
    else if (em) out.push({ tag: "em", children: parseInline(em) });
    else if (g.del) out.push({ tag: "del", children: parseInline(g.del) });
    else if (g.br) out.push({ tag: "br", children: [] });
    else if (g.href) out.push({ tag: "a", href: g.href, children: [g.label || g.href] });
    else out.push({ tag: "a", href: g.url, children: [g.url] });
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function el(tag, ...children) {
  const node = document.createElement(tag);
  node.append(...children);
  return node;
}

const inline = (text) => parseInline(text).map(toNode);

function toNode(token) {
  if (typeof token === "string") return token;
  const node = el(token.tag, ...token.children.map(toNode));
  if (token.href) {
    node.href = token.href;
    node.target = "_blank";
    node.rel = "noopener noreferrer";
  }
  return node;
}

function renderBlock(block) {
  switch (block.type) {
    case "code": {
      const copy = el("button", "Copier");
      copy.type = "button";
      copy.dataset.copy = "code";
      const pre = el("pre", el("code", block.text));
      pre.tabIndex = 0;
      const node = el("div", el("div", el("span", block.lang), copy), pre);
      node.className = "code";
      node.translate = false;
      return node;
    }
    // La question est un h2 : les titres de la réponse commencent en h3.
    case "heading": return el(`h${Math.min(Math.max(block.level + 1, 3), 6)}`, ...inline(block.text));
    case "rule": return el("hr");
    case "quote": return el("blockquote", ...splitBlocks(block.text).map(renderBlock));
    case "table": {
      const [head, ...rows] = block.rows;
      const table = el(
        "table",
        el("thead", el("tr", ...head.map((cell) => el("th", ...inline(cell))))),
        el("tbody", ...rows.map((row) => el("tr", ...head.map((_, i) => el("td", ...inline(row[i] ?? "")))))),
      );
      const node = el("div", table);
      node.className = "table";
      node.tabIndex = 0;
      return node;
    }
    case "list": {
      const list = el(block.ordered ? "ol" : "ul", ...block.items.map((item) => el("li", ...splitBlocks(item).map(renderBlock))));
      if (block.ordered) list.start = block.first;
      return list;
    }
    default: return el("p", ...inline(block.text));
  }
}

const rendered = new WeakMap();

/** Rend `text` dans `root` en ne touchant que les blocs qui ont changé. */
export function render(root, text) {
  const before = rendered.get(root) ?? [];
  const blocks = splitBlocks(text);
  blocks.forEach((block, i) => {
    const old = before[i];
    if (old && old.type === block.type && old.raw === block.raw) return;
    const current = root.children[i];
    if (old?.type === "code" && block.type === "code" && old.lang === block.lang) {
      // Garde le défilement horizontal et le bouton pendant l'écriture.
      current.querySelector("code").textContent = block.text;
    } else if (current) current.replaceWith(renderBlock(block));
    else root.append(renderBlock(block));
  });
  while (root.children.length > blocks.length) root.lastElementChild.remove();
  rendered.set(root, blocks);
}
