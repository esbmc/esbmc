// fill() sorts before main(), so its loop is converted first (esbmc#13860).
fn fill(t: &mut u32) {
    let mut j = 0usize;
    esbmc::loop_invariant(|| j <= 2 && *t <= 1);
    while j < 2 {
        *t = 1;
        j += 1;
    }
}

fn main() {
    let mut t = 0u32;
    let mut i = 0usize;
    esbmc::loop_invariant(|| i <= 3 && t <= 1);
    while i < 3 {
        fill(&mut t);
        i += 1;
    }
    assert!(t <= 1);
}
