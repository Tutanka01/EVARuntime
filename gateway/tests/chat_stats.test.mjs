// Mesures sous une réponse de la page de discussion. Lancé par test_chat_page.py.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../static/chat/stats.js", import.meta.url), "utf8");
const { measures } = await import(`data:text/javascript,${encodeURIComponent(source)}`);

test("vitesse, tokens, durée", () => {
  assert.deepEqual(measures(2340, { completion_tokens: 80 }, { predicted_n: 80, predicted_per_second: 42.34 }),
    ["42,3 tokens/s", "80 tokens", "2,3 s"]);
});

test("rien n'est inventé quand le serveur n'a pas donné ses chiffres", () => {
  assert.deepEqual(measures(1700), ["1,7 s"]);
  assert.deepEqual(measures(300, undefined, { predicted_n: 1, predicted_per_second: 1e6 }), ["0,3 s"]);
});

test("durées longues", () => {
  assert.deepEqual(measures(59_960), ["1 min 0 s"]);
  assert.deepEqual(measures(72_400), ["1 min 12 s"]);
});
