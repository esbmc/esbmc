static LIMIT: u32 = 10;
fn main() {
    let mut i = 0;
    esbmc::loop_invariant(|| i <= LIMIT);
    while i < LIMIT {
        i += 1;
    }
    assert!(i <= 10);
}
