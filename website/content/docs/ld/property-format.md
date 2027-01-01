---
title: Property Format
weight: 3
---

Safety properties are written in a YAML file passed to ESBMC with `--ld-props`.
Each property is encoded as an assertion checked on every scan cycle. This page
specifies the file structure and the five supported property kinds.

## File structure

```yaml
properties:
  - id: <string>                  # unique within the file
    kind: <property-kind>
    description: <string>         # optional; shown in counterexamples
    justification: <string>       # required for 'response' and 'reachability'
    # kind-specific fields (see below)
```

The `id` names the property; a file that repeats an `id` is refused. The
optional `description` is copied verbatim into
the assertion comment, so it appears in the ESBMC counterexample and identifies
which property failed. Variable names in expressions must match the identifiers
declared in the PLCopen XML `<variable name="...">` elements exactly
(case-sensitive), and each must be a `BOOL`; any other type is rejected with a
diagnostic.

## Property kinds

### `mutual_exclusion`

Of two or more BOOL variables, no two are `TRUE` at the same time. With three or
more variables the check is pairwise, so two of them energised together
violate it even while a third is off
([#8214](https://github.com/esbmc/esbmc/pull/8214)).

```yaml
- id: P1
  kind: mutual_exclusion
  variables: [Motor_Forward, Motor_Reverse]
  description: "Forward and Reverse coils must never be energised simultaneously"
```

The encoding is [sound and complete](#soundness-and-completeness).

### `invariant`

A Boolean expression over LD variables holds at all times.

```yaml
- id: P2
  kind: invariant
  expression: "ESD_Valve_Closed || !High_Pressure_Alarm"
  description: "ESD valve must be closed when the high-pressure alarm is active"
```

Expression syntax: declared variable names, `!` (negation), `&&` (conjunction),
`||` (disjunction), and `(...)` for grouping. The encoding is [sound and complete](#soundness-and-completeness).

### `absence`

A Boolean expression never holds (the dual of `invariant`).

```yaml
- id: P3
  kind: absence
  expression: "OL_Trip && Motor_Forward"
  description: "Motor must not run forward when the overload trip is active"
```

The encoding is [sound and complete](#soundness-and-completeness).

### `response`

Whenever a `trigger` variable is held `TRUE`, a `response` variable becomes
`TRUE` within `max_scans` scan iterations. The check is **level-triggered**: an
auxiliary counter counts consecutive scans in which `trigger` is `TRUE` and
`response` is not, and resets whenever `trigger` goes `FALSE` or `response`
becomes `TRUE`. If the trigger is released before the bound is reached, no
violation is reported — the property constrains sustained trigger conditions,
not one-shot edges.

```yaml
- id: P4
  kind: response
  trigger: Start_Button
  response: Conveyor_Running
  max_scans: 5
  justification: "TON1_PT is 2 ticks; worst-case 3 scans + 2-scan margin"
```

The encoding is sound, but **bounded** by `max_scans`. The bound must be justified by timing
analysis (recorded in the required `justification` field).

### `reachability`

A target state is reachable — useful for liveness checks. The property is
encoded as an assertion that fails when the target state is reached, so the
ESBMC verdict reads inverted: `VERIFICATION FAILED` under BMC means the target
state **was reached** (the liveness goal is attainable), while
`VERIFICATION SUCCESSFUL` under k-induction means it was **proved
unreachable**.

```yaml
- id: P5
  kind: reachability
  expression: "Belt_1 && Belt_2 && Conveyor_Running"
  description: "Full-speed operation state must be reachable"
  justification: "Liveness check: all three outputs true simultaneously"
```

A proof by k-induction covers every scan, but k-induction may end without a
verdict for a state that is unreachable. BMC shows only that the state is not
reached up to the unwinding bound.

## Soundness and completeness

| Kind               | Sound? | Complete?        | Notes                                            |
|--------------------|--------|------------------|--------------------------------------------------|
| `mutual_exclusion` | Yes    | Yes              | Checked every scan                               |
| `invariant`        | Yes    | Yes              | As above                                         |
| `absence`          | Yes    | Yes              | As above                                         |
| `response`         | Yes    | Bounded          | Requires a justified `max_scans`                 |
| `reachability`     | Yes    | Yes              | `VERIFICATION FAILED` means the state was reached |

"Sound" and "complete" describe the encoding: the assertion fails exactly when
the property is violated. They do not promise a verdict. BMC checks only up to
its bound, and k-induction proves a property only if it finds a `k` at which the
property is inductive; with `--unlimited-k-steps` it may not terminate.

## Example: motor interlock

```yaml
properties:
  - id: P1
    kind: mutual_exclusion
    variables: [Motor_Forward, Motor_Reverse]
    description: "Forward and Reverse coils must never be simultaneously energised"

  - id: P2
    kind: response
    trigger: Start_Button
    response: Motor_Forward
    max_scans: 3
    justification: "Direct coil; no timer; response in same scan cycle + 2 margin"

  - id: P3
    kind: invariant
    expression: "Motor_Forward || !Start_Fwd || Motor_Reverse"
    description: "Forward start only activates the forward coil (not reverse)"
```
