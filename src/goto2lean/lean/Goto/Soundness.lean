import Goto.Wp

namespace Goto

variable {P : Program}

theorem wp_step {c d : Config} (s : Step P c d) (h : wp P c.pc c.σ) :
    wp P d.pc d.σ := by
  rw [wp_eq] at h
  cases s with
  | skip hi => simpa [hi, wpInstr] using h
  | assign hi => simpa [hi, wpInstr] using h
  | havoc v hi => simp only [hi, wpInstr] at h; exact h v
  | assume hi hg => simp only [hi, wpInstr] at h; exact h hg
  | assert hi _ => simp only [hi, wpInstr] at h; exact h.2
  | jump hi hg => simp only [hi, wpInstr] at h; exact (h.1 hg).2
  | fall hi hg => simp only [hi, wpInstr] at h; exact h.2 hg

theorem wp_not_fails {c : Config} (h : wp P c.pc c.σ) : ¬ Fails P c := by
  rintro ⟨g, hi, hf⟩
  simp only [wp_eq P c.pc, hi, wpInstr, hf] at h
  exact Bool.false_ne_true h.1

theorem wp_reach {c d : Config} (r : Reach P c d) (h : wp P c.pc c.σ) :
    wp P d.pc d.σ := by
  induction r with
  | refl => exact h
  | tail _ s ih => exact wp_step s ih

theorem wp_sound {c : Config} (h : wp P c.pc c.σ) : SafeFrom P c :=
  fun _ r => wp_not_fails (wp_reach r h)

theorem safe_of_wp (h : ∀ σ, wp P 0 σ) : Safe P :=
  fun σ => wp_sound (h σ)

theorem Reach.head {c d e : Config} (s : Step P c d) (r : Reach P d e) :
    Reach P c e := by
  induction r with
  | refl => exact .tail .refl s
  | tail _ s' ih => exact .tail ih s'

theorem SafeFrom.step {c d : Config} (h : SafeFrom P c) (s : Step P c d) :
    SafeFrom P d :=
  fun e r => h e (r.head s)

/-- With forward jumps only, `wp` rejects no safe program. -/
theorem wp_complete (hf : Forward P) (pc : Nat) (σ : State)
    (h : SafeFrom P ⟨pc, σ⟩) : wp P pc σ := by
  rw [wp_eq]
  match hi : P[pc]? with
  | none => trivial
  | some .halt => trivial
  | some .skip => exact wp_complete hf _ _ (h.step (.skip hi))
  | some (.assign x e) => exact wp_complete hf _ _ (h.step (.assign hi))
  | some (.havoc t x) =>
    exact fun v => wp_complete hf _ _ (h.step (.havoc v hi))
  | some (.assume g) =>
    exact fun hg => wp_complete hf _ _ (h.step (.assume hi hg))
  | some (.assert g) =>
    have hg : g.eval σ = true := by
      cases e : g.eval σ
      · exact absurd ⟨g, hi, e⟩ (h _ .refl)
      · rfl
    exact ⟨hg, wp_complete hf _ _ (h.step (.assert hi hg))⟩
  | some (.goto g k) =>
    have hk := hf _ _ _ hi
    exact ⟨fun hg => ⟨hk, wp_complete hf _ _ (h.step (.jump hi hg))⟩,
      fun hg => wp_complete hf _ _ (h.step (.fall hi hg))⟩
termination_by P.length - pc
decreasing_by
  all_goals
    have := (List.getElem?_eq_some_iff.mp hi).1
    omega

theorem safe_iff_wp (hf : Forward P) : Safe P ↔ ∀ σ, wp P 0 σ :=
  ⟨fun h σ => wp_complete hf 0 σ (h σ), safe_of_wp⟩

end Goto
