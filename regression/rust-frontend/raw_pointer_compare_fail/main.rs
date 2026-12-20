fn main() {
    let a = [1u32, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let p = &a[0] as *const u32;
    let q = &a[i] as *const u32;
    assert!(p < q, "a later element has a higher address");
}
