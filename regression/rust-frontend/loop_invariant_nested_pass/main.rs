fn main() {
    let n = esbmc::any_u8() as u32;
    let mut i = 0u32;
    let mut s = 0u32;
    esbmc::loop_invariant(|| i <= n && s == i);
    while i < n {
        let mut j = 0u32;
        esbmc::loop_invariant(|| j <= n);
        while j < n {
            j += 1;
        }
        s += 1;
        i += 1;
    }
    assert!(s == n);
}
