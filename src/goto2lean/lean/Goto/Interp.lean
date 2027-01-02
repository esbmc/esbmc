import Goto.Semantics

/-! An executable interpreter, proved to take exactly the steps of `Step` once
the nondeterministic values are chosen. -/
namespace Goto

abbrev Choice := (t : Ty) → t.Val

def Choice.zero : Choice
  | .bool => false
  | .bv _ => 0

/-- The successor of `c`, if any, using `v` for a `havoc`. -/
def next (v : Choice) (P : Program) (c : Config) : Option Config :=
  match P[c.pc]? with
  | none | some .halt => none
  | some .skip => some ⟨c.pc + 1, c.σ⟩
  | some (.assign (t := t) x e) => some ⟨c.pc + 1, c.σ.set t x (e.eval c.σ)⟩
  | some (.havoc t x) => some ⟨c.pc + 1, c.σ.set t x (v t)⟩
  | some (.assume g) | some (.assert g) =>
    if g.eval c.σ then some ⟨c.pc + 1, c.σ⟩ else none
  | some (.goto g k) =>
    some ⟨if g.eval c.σ then k else c.pc + 1, c.σ⟩

theorem step_of_next {v : Choice} {P : Program} {c d : Config}
    (h : next v P c = some d) : Step P c d := by
  unfold next at h
  split at h
  · contradiction
  · contradiction
  · next hi => cases h; exact .skip hi
  · next hi => cases h; exact .assign hi
  · next t _ hi => cases h; exact .havoc (v t) hi
  · next g hi =>
    split at h
    · next hg => cases h; exact .assume hi hg
    · contradiction
  · next g hi =>
    split at h
    · next hg => cases h; exact .assert hi hg
    · contradiction
  · next g k hi =>
    cases h
    cases hg : g.eval c.σ
    · exact .fall hi hg
    · exact .jump hi hg

theorem next_of_step {P : Program} {c d : Config} (s : Step P c d) :
    ∃ v, next v P c = some d := by
  cases s with
  | havoc x hi =>
    rename_i t _
    refine ⟨fun t' => if h : t = t' then h ▸ x else Choice.zero t', ?_⟩
    simp [next, hi]
  | skip hi => exact ⟨.zero, by simp [next, hi]⟩
  | assign hi => exact ⟨.zero, by simp [next, hi]⟩
  | assume hi hg => exact ⟨.zero, by simp [next, hi, hg]⟩
  | assert hi hg => exact ⟨.zero, by simp [next, hi, hg]⟩
  | jump hi hg => exact ⟨.zero, by simp [next, hi, hg]⟩
  | fall hi hg => exact ⟨.zero, by simp [next, hi, hg]⟩

/-- `n` steps, choosing `vs k` at step `k`; a stuck configuration stays put. -/
def run (vs : Nat → Choice) (P : Program) (c : Config) : Nat → Config
  | 0 => c
  | n + 1 => (next (vs n) P (run vs P c n)).getD (run vs P c n)

theorem reach_run (vs : Nat → Choice) (P : Program) (c : Config) (n : Nat) :
    Reach P c (run vs P c n) := by
  induction n with
  | zero => exact .refl
  | succ n ih =>
    rw [run]
    cases h : next (vs n) P (run vs P c n) with
    | none => exact ih
    | some d => exact .tail ih (step_of_next h)

theorem run_congr {vs ws : Nat → Choice} {P : Program} {c : Config} {n : Nat}
    (h : ∀ k < n, vs k = ws k) : run vs P c n = run ws P c n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [run, run, ih (fun k hk => h k (by omega)), h n (by omega)]

theorem run_of_reach {P : Program} {c d : Config} (r : Reach P c d) :
    ∃ vs n, run vs P c n = d := by
  induction r with
  | refl => exact ⟨fun _ => Choice.zero, 0, rfl⟩
  | @tail d e _ s ih =>
    obtain ⟨vs, n, hn⟩ := ih
    obtain ⟨v, hv⟩ := next_of_step s
    let ws : Nat → Choice := fun k => if k = n then v else vs k
    have hw : run ws P c n = d := by
      rw [← hn]
      exact run_congr fun k hk => by simp [ws, Nat.ne_of_lt hk]
    refine ⟨ws, n + 1, ?_⟩
    rw [run, hw]
    simp [ws, hv]

def fails (P : Program) (c : Config) : Bool :=
  match P[c.pc]? with
  | some (.assert g) => !g.eval c.σ
  | _ => false

theorem fails_iff (P : Program) (c : Config) : fails P c = true ↔ Fails P c := by
  unfold fails Fails
  split
  · next g h => simp [h]
  · next h =>
    constructor
    · intro x; contradiction
    · rintro ⟨g, hg, _⟩; exact (h g hg).elim

/-- The interpreter finds a failure exactly when there is one, so replaying a
counterexample proves a program unsafe. -/
theorem not_safeFrom_iff_run (P : Program) (c : Config) :
    ¬ SafeFrom P c ↔ ∃ vs n, fails P (run vs P c n) = true := by
  constructor
  · intro h
    refine Classical.byContradiction fun none => h fun d r hf => none ?_
    obtain ⟨vs, n, hn⟩ := run_of_reach r
    exact ⟨vs, n, by rw [hn, fails_iff]; exact hf⟩
  · rintro ⟨vs, n, hf⟩ h
    exact h _ (reach_run vs P c n) ((fails_iff _ _).mp hf)

end Goto
