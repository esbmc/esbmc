// esbmc-oracle: not inductive
fn main() {
    let n = esbmc::any_u16() as u32;
    let mut i = 0u32;
    let mut c = 0u32;
    esbmc::loop_invariant(|| i <= n && c == i);
    while i < n {
        i += 1;
        if i % 2 == 0 { continue; }
        c += 1;
    }
    assert!(c <= n);
}
