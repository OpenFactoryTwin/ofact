<!-- This file was developed with AI assistance. -->
# 0056. Give equal parts one label again on the static export

- Status: accepted
- Date: 2026-12-02
- Affects: ofact.twin.repository_services.serialization.static_state_model

## Context
A Static State Model lists equal parts as one row with `amount` (e.g. `black_t_shirt_pa`,
100). The import makes every part individual by appending its identification to the label
(`individualize_parts`). The export wrote every part as its own row with that label, so each
save / load round added a number (`… 168` → `… 168 1258` → `… 168 1258 1663`), and a second
export differed from the first. Models saved by the Operator UI grew this way.

## Decision
We will strip only the suffix the import added (` <identification>` of the object) on export,
write equal parts (same label and parameters) as one row with `amount`, and number equally
named parts with different parameters `_2`, `_3` … in a fixed order (user, 2026-12-02).

## Consequences
- Positive: a second export equals the first; labels that were individual before (e.g. a part
  number, or a label that already grew) stay as they are; files stay small.
- Negative: two parts that differ only in their individual label are written as one row
  (they have the same parameters, so the model does not change).
- Follow-up: part references (`part_of`, `parts`, `stored_entities`) name each new label
  once; the row order of the Part sheet is sorted by label.

## Alternatives considered
| Option | Rejected because |
|---|---|
| Stop individualizing on import | parts are looked up by label in the import; a larger change in a legacy path |
| Strip every trailing number | would cut a part number or a label that was individual before (user) |
