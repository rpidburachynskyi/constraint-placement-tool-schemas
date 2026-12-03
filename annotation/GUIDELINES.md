# Annotation guidelines: constraints stated in tool parameter descriptions (v1, 05.11.2026)

Each item is one parameter of a tool: its name, its JSON Schema node *without* the description, whether the parent
schema lists it as required, and its description text.

## What counts as a constraint

A **machine-checkable, unconditional** restriction on the value, stated in the description, of one of five types:

| type | means | JSON Schema keyword(s) |
|---|---|---|
| enum | a closed, exhaustive list of allowed values | `enum` (for arrays: `items.enum`) |
| format | a fixed, checkable textual format: date, date-time, time, email, uuid, uri, or a date/time template such as `MM/DD/YYYY`, `HH:MM` | `format` or `pattern` |
| range | numeric bounds, string length bounds, number of array items, or numeric bounds on array items | `minimum`, `maximum`, `exclusiveMinimum`, `minLength`, `maxLength`, `minItems`, `maxItems`, `items.minimum`, … |
| default | the one specific value used when the argument is omitted | `default` |
| required | the argument must always be supplied | parent `required` |

**Unconditional** means it holds for every call. NOT a constraint:
- examples: "e.g.", "such as", "for example", "like", "options include … etc.";
- soft advice: "typically", "usually", "recommended", "start small";
- conditional rules: "Required when X", "Used by: set (required)", "Default true on first run", "default 100 / 500";
- descriptive defaults with no concrete value: "defaults to the current date", "uses default if not provided",
  "Default: workspace root" (no literal value), "Default is empty" counts only for arrays (value `[]`) or when the
  literal empty string is quoted;
- composite free-text formats that need judgement to check: 'City, State', 'Street, City, Country', file paths,
  "a valid JSON string", "RRULE format";
- a numeric bound in a different unit than the value ("in seconds … must not exceed 730 days");
- a value range that the same description breaks with a sentinel ("1.0 to 5.0; use 0 for dontcare").
A constraint that the schema already encodes (shown in the schema node) is not listed again.

## Task P (precision): judge the proposed keywords

You get `proposed`: keywords a tool added from the description. For each keyword decide:
- `correct` — the description states exactly this as an unconditional constraint, with this value;
- `incorrect` — wrong value, wrong type of constraint, conditional, example, soft, or not stated.
Answer per item: `{"item": ..., "correct": true|false, "wrong_keywords": [...], "reason": "..."}`.
`correct` is true only if every proposed keyword is correct.

## Task R (recall): list the constraints yourself

You do NOT get any proposed keywords. List every constraint (per the table above) that the description states and
the schema node does not already encode. Answer per item:
`{"item": ..., "constraints": [{"type": "enum|format|range|default|required", "keyword": "<JSON Schema keyword>", "value": <value>}]}`
— an empty list if there is none. Be strict: when in doubt whether it is unconditional, leave it out and say why in
an optional `"doubt"` field.
