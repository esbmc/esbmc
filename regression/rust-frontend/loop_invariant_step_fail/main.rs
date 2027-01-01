// esbmc-oracle: not inductive
fn main() {
    let n = esbmc::any_u16() as u32;
    let mut i = 0u32;
    let mut s = 0u32;
    esbmc::loop_invariant(|| i <= n && s == 0);
    while i < n {
        i += 1;
        s += 1;
    }
    assert!(s == n);
}
