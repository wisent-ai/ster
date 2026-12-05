# Desktop request bodies: what a left-out field means

A `ster request <operation>` body is one JSON object whose fields are the
operation's CLI flags in camelCase ([desktop requests](../guide/desktop-requests.md)).
This page says, for every kind of field, what a body that leaves it out asks
for. A field of any kind not named here is required: a body that leaves it out
is refused before anything runs (`ster.request.body-shape`), naming it.

- **An optional value** (a path, a number, a word the flag takes once): left
  out, the request names none, exactly as the command run without that flag.
  `adapter` left out loads the bare checkpoint; `topP` left out samples from the
  whole distribution; `condition` left out steers unconditionally.
- **A list** (`steering`, `ablate`, `ablateEverywhere`, `stop`, `sources`,
  `artifacts` and every other field the flag takes repeatedly or
  comma-separated): left out, the list is empty, exactly as the command run
  without that flag. An operation that needs entries in the list refuses an
  empty one as it refuses one entry too few (`ster.request.list-short`).
- **A switch** (`full`, `below`, `checkpointActivations` and every other field
  a flag without a value sets): left out, it is off, exactly as the command run
  without that flag.
- **A map** (`layerStrengths` and every other field keyed by name or layer):
  left out, it holds no entry.

Nothing else is filled in for the caller: a body that leaves out a number, a
text or a choice the operation needs is refused naming it.
