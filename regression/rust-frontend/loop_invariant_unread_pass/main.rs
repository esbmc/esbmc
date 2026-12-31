// Without --loop-invariant-check the invariant, false after one iteration, has no effect.
fn main() {
    let mut i = 0u32;
    esbmc::loop_invariant(|| i == 0);
    while i < 3 {
        i += 1;
    }
    assert!(i == 3);
}
