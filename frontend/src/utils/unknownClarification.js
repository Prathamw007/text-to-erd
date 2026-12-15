function escapeRegExp(str) {
  return String(str || "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function pluralizeEntity(name) {
  const clean = String(name || "item").trim();
  if (!clean) return "items";
  const lower = clean.toLowerCase();
  if (lower.endsWith("y") && !/[aeiou]y$/.test(lower)) {
    return `${clean.slice(0, -1)}ies`;
  }
  if (/(s|x|z|ch|sh)$/.test(lower)) {
    return `${clean}es`;
  }
  return `${clean}s`;
}

function entityPattern(entityName) {
  const clean = String(entityName || "").trim();
  const plural = pluralizeEntity(clean);
  return `(?:${escapeRegExp(clean)}|${escapeRegExp(plural)})`;
}

function detectBound(sentence, subjectEntity, objectEntity) {
  if (!sentence || !subjectEntity || !objectEntity) return null;
  const subj = entityPattern(subjectEntity);
  const obj = entityPattern(objectEntity);

  const manyRe = new RegExp(
    `\\b(?:each|every|one|a|an)\\s+${subj}\\b[^.;]*\\b(?:many|multiple|several)\\s+${obj}\\b`,
    "i"
  );
  if (manyRe.test(sentence)) return "many";

  const oneRe = new RegExp(
    `\\b(?:each|every|one|a|an)\\s+${subj}\\b[^.;]*\\b(?:one|single)\\s+${obj}\\b`,
    "i"
  );
  if (oneRe.test(sentence)) return "one";

  return null;
}

export function buildClarificationPrompt({
  entityA,
  entityB,
  predicateText,
  evidenceText,
}) {
  const aName = entityA || "Entity A";
  const bName = entityB || "Entity B";
  const pluralA = pluralizeEntity(aName);
  const pluralB = pluralizeEntity(bName);
  const pred = (predicateText || "").trim();
  const predPhrase = pred ? ` (${pred})` : "";

  const aToB = detectBound(evidenceText, aName, bName);
  const bToA = detectBound(evidenceText, bName, aName);

  if (aToB === "one" && !bToA) {
    return {
      known: `We know that each ${aName} connects to one ${bName}${predPhrase}.`,
      unknown: `We do not know whether multiple ${pluralA} can connect to the same ${bName}.`,
      question: `Can multiple ${pluralA} relate to one ${bName}?`,
    };
  }

  if (bToA === "many" && !aToB) {
    return {
      known: `We know that one ${bName} can relate to multiple ${pluralA}.`,
      unknown: `The description does not tell us whether one ${aName} can relate to multiple ${pluralB} or only one.`,
      question: `Can one ${aName} relate to multiple ${pluralB}?`,
    };
  }

  if (aToB === "many" && !bToA) {
    return {
      known: `We know that one ${aName} can relate to multiple ${pluralB}.`,
      unknown: `The description does not tell us whether one ${bName} can relate to multiple ${pluralA} or only one.`,
      question: `Can one ${bName} relate to multiple ${pluralA}?`,
    };
  }

  if (bToA === "one" && !aToB) {
    return {
      known: `We know that each ${bName} connects to one ${aName}${predPhrase}.`,
      unknown: `We do not know whether one ${aName} can relate to multiple ${pluralB}.`,
      question: `Can one ${aName} relate to multiple ${pluralB}?`,
    };
  }

  return {
    known: `We know that ${aName} and ${bName} are related${predPhrase}.`,
    unknown: `The description does not specify how many ${pluralB} can relate to one ${aName}, or how many ${pluralA} can relate to one ${bName}.`,
    question: `How many ${pluralA} can relate to how many ${pluralB}?`,
  };
}

export function buildCardinalityOptions(entityA, entityB) {
  const aName = entityA || "Entity A";
  const bName = entityB || "Entity B";
  const pluralA = pluralizeEntity(aName);
  const pluralB = pluralizeEntity(bName);

  return [
    {
      value: "1:1",
      label: "1:1",
      description: `One ${aName} relates to one ${bName}, and one ${bName} relates to one ${aName}.`,
    },
    {
      value: "1:N",
      label: "1:N",
      description: `One ${aName} can relate to many ${pluralB}; each ${bName} relates to one ${aName}.`,
    },
    {
      value: "N:1",
      label: "N:1",
      description: `Many ${pluralA} relate to one ${bName}; each ${aName} relates to one ${bName}.`,
    },
    {
      value: "M:N",
      label: "M:N",
      description: `Many ${pluralA} can relate to many ${pluralB}, and many ${pluralB} can relate to many ${pluralA}.`,
    },
  ];
}
