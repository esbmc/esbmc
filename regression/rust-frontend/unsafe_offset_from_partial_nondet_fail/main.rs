fn main() {
    let a = [[0u8; 3]; 4];
    let p = a.as_ptr();
    let i: usize = esbmc::any_usize();
    esbmc::assume(i <= 12 && i % 4 == 0);
    let q = unsafe { p.byte_add(i) };
    let d = unsafe { p.offset_from(q) };
    assert!(d <= 0);
}
