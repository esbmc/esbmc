fn main() {
    let mut a = [0u8; 4];
    let mut i = 0usize;
    esbmc::loop_invariant(|| i <= 3);
    while i < 3 {
        let p = &mut a[i];
        *p = 1;
        i += 1;
    }
    assert!(a[0] == 0);
}
