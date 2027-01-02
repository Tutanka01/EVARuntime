// Analyse Markdown de la page de discussion. Lancé par test_chat_page.py.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

// Import par URL « data: » : le dépôt n'a pas de package.json qui déclare ces .js en modules.
const source = readFileSync(new URL("../static/chat/markdown.js", import.meta.url), "utf8");
const { splitBlocks, parseInline } = await import(`data:text/javascript,${encodeURIComponent(source)}`);

const types = (text) => splitBlocks(text).map((block) => block.type);

test("découpe en blocs", () => {
  assert.deepEqual(types("Texte\nsuite\n\n# T\n- a\n- b\n\n> q\n\n---\n\n|a|b|\n|-|-|\n|1|2|"),
    ["paragraph", "heading", "list", "quote", "rule", "table"]);
  assert.deepEqual(types("Voici :\n- a\n- b"), ["paragraph", "list"]);
  assert.deepEqual(types("Né en\n1984. Puis"), ["paragraph"]);
});

test("un bloc de code non fermé garde son contenu pendant le streaming", () => {
  const [block, ...rest] = splitBlocks("```py\n# pas un titre\n\n- pas une liste");
  assert.equal(block.type, "code");
  assert.equal(block.lang, "py");
  assert.equal(block.text, "# pas un titre\n\n- pas une liste");
  assert.equal(rest.length, 0);
});

test("listes imbriquées, numérotation et code dans un élément", () => {
  const [list] = splitBlocks("3. un\n  - a\n  - b\n\n4. deux\n   ```\n   x\n\n   y\n   ```");
  assert.equal(list.first, 3);
  assert.equal(list.items.length, 2);
  assert.deepEqual(types(list.items[0]), ["paragraph", "list"]);
  assert.equal(splitBlocks(list.items[1])[1].text, "x\n\ny");
});

test("chaque préfixe d'une réponse se découpe sans erreur ni boucle", () => {
  const text = "# T\n1. a\n  - b\n\n```js\nx\n```\n|a|b|\n|-|-|\n|1|2|\n> q\n**g** `c` [l](https://e.fr)\n- \n*\n";
  for (let i = 0; i <= text.length; i++) splitBlocks(text.slice(0, i)).forEach((b) => parseInline(b.text ?? ""));
});

test("texte en ligne", () => {
  assert.deepEqual(parseInline("**a** `b*c*`"),
    [{ tag: "strong", children: ["a"] }, " ", { tag: "code", children: ["b*c*"] }]);
  assert.deepEqual(parseInline("snake_case_nom et 2 * 3 * 4"), ["snake_case_nom et 2 * 3 * 4"]);
});

test("seuls les liens http(s) sont cliquables, le HTML reste du texte", () => {
  for (const text of ["[x](javascript:alert(1))", "[x](data:text/html,a)", "<img src=x onerror=alert(1)>", "<script>a</script>"]) {
    assert.deepEqual(parseInline(text), [text]);
  }
  assert.equal(parseInline("![i](https://e.fr/a.png)")[0].tag, "a");
  assert.deepEqual(parseInline("voir https://e.fr/a."),
    ["voir ", { tag: "a", href: "https://e.fr/a", children: ["https://e.fr/a"] }, "."]);
});
