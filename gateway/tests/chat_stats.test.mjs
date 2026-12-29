// Mesures d'une réponse de la page de discussion. Lancé par test_chat_page.py.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../static/chat/stats.js", import.meta.url), "utf8");
const { duration, measure } = await import(`data:text/javascript,${encodeURIComponent(source)}`);

const phases = (marks) => measure(marks).phases.map(({ name, ms }) => [name, ms]);

test("les phases couvrent toute la durée", () => {
  assert.deepEqual(phases({ sent: 100, first: 900, wrote: 3900, end: 9900 }),
    [["start", 800], ["think", 3000], ["write", 6000]]);
  assert.deepEqual(phases({ sent: 100, first: 900, wrote: 900, end: 9900 }), [["start", 800], ["write", 9000]]);
  // Arrêtée pendant la réflexion : aucun mot écrit.
  assert.deepEqual(phases({ sent: 100, first: 900, wrote: 0, end: 4900 }), [["start", 800], ["think", 4000]]);
});

test("les chiffres du serveur sont repris, jamais inventés", () => {
  const marks = { sent: 0, first: 500, wrote: 500, end: 2500 };
  const usage = { prompt_tokens: 1200, completion_tokens: 80 };
  const full = measure({ ...marks, usage, timings: { predicted_n: 80, predicted_per_second: 42.34, cache_n: 1000 } });
  assert.deepEqual([full.speed, full.generated, full.read, full.cached, full.total], [42.34, 80, 1200, 1000, 2500]);
  const stopped = measure(marks);
  assert.deepEqual([stopped.speed, stopped.generated, stopped.read, stopped.cached], [null, null, null, null]);
  assert.equal(measure({ ...marks, timings: { predicted_n: 1, predicted_per_second: 1e6 } }).speed, null);
});

test("durées lisibles", () => {
  assert.equal(duration(840), "0,8 s");
  assert.equal(duration(59_960), "1 min 0 s");
  assert.equal(duration(72_400), "1 min 12 s");
});
