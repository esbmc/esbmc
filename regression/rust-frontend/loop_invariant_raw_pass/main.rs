fn main() {
    let mut a = [0u32; 2];
    let mut i = 0usize;
    esbmc::loop_invariant(|| i <= 2);
    while i < 2 { let p = &mut a[i]; *p = 1; i += 1; }
    let q = &raw const a[0];
    let _z = unsafe { *q };
    assert!(i == 2);
}
