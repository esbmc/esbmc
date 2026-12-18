fn main() {
    let x = esbmc::any_u32();
    let n = esbmc::any_u32();
    esbmc::assume(n < 32);
    let r = unsafe { x.unchecked_shl(n) };
    assert!(r == x << n);
    let q = unsafe { x.unchecked_shr(n) };
    assert!(q == x >> n);
}
