import assert from "node:assert/strict";
import test from "node:test";
import {
  buildCardinalityOptions,
  buildClarificationPrompt,
} from "./unknownClarification.js";

test("buildClarificationPrompt identifies missing B->A bound when A->B is one", () => {
  const prompt = buildClarificationPrompt({
    entityA: "satellite",
    entityB: "ground station",
    predicateText: "transmits to",
    evidenceText: "Each satellite transmits telemetry to a single ground station.",
  });
  assert.match(prompt.known, /each satellite connects to one ground station/i);
  assert.match(prompt.question, /multiple satellites relate to one ground station/i);
});

test("buildClarificationPrompt identifies missing A->B bound when B->A is many", () => {
  const prompt = buildClarificationPrompt({
    entityA: "traveler",
    entityB: "villa",
    predicateText: "reserve",
    evidenceText: "Travelers reserve boutique villas, and each villa can host multiple travelers.",
  });
  assert.match(prompt.known, /one villa can relate to multiple travelers/i);
  assert.match(prompt.question, /one traveler relate to multiple villas/i);
});

test("buildClarificationPrompt stays neutral when neither direction is established", () => {
  const prompt = buildClarificationPrompt({
    entityA: "doctor",
    entityB: "patient",
    predicateText: "treats",
    evidenceText: "Doctors treat patients.",
  });
  assert.match(prompt.known, /doctor and patient are related/i);
  assert.match(prompt.question, /How many doctors can relate to how many patients/i);
});

test("buildCardinalityOptions returns all four plain-language choices with entity names", () => {
  const opts = buildCardinalityOptions("member", "book");
  assert.deepEqual(
    opts.map((o) => o.value),
    ["1:1", "1:N", "N:1", "M:N"]
  );
  assert.match(opts[1].description, /One member can relate to many books/i);
  assert.match(opts[2].description, /Many members relate to one book/i);
  assert.match(opts[3].description, /Many members can relate to many books/i);
});
