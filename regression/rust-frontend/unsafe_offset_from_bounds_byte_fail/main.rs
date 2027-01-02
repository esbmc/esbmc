fn main() {
    let a = [1u8, 2];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 3);
    let p = a.as_ptr();
    let q = p.wrapping_add(i);
    let d = unsafe { q.offset_from(p) };
    assert!(d == i as isize);
}
