# goto-symex verification log

New entries of the [goto-symex verification plan](../goto-symex-verification-plan.md),
one file each, so that two open PRs do not conflict. Entries written before
2026-12-26 are in §15 and §16 of the plan and stay there.

To record a result, add `YYYY-MM-DD-<topic>.md` with a topic that is specific
to the change, for example `2026-12-26-r165-string-replace-count.md`:

```markdown
# <What was found or done>

- **Belongs to:** §16 Q6 (or §15 M9, WI-5, ...)
- **Finding:** R165, High (false SUCCESSFUL), fixed (leave out if none)
- **Continues:** <the entry this one follows, or closes a residual of, if any>

<What was wrong, what changed, how it was measured, what is not done.>
```

- Do not edit the plan or an older entry to add a result or to mark a residual
  closed: say so in the new entry, under **Continues**. Correct a statement that
  is wrong where it stands.
- The **Finding** line and the text replace the §9.2 row. For the next free
  number, look in §9.2, in this folder and in open PRs.
- Do not list the entries in this file or in the plan: the file names are the
  index. `grep -rl 'R165' docs/roadmap` finds a finding, and
  `grep -rl 'Belongs to:.*Q6' docs/roadmap/goto-symex-verification-log` the
  entries of a section.
