fn main() {
    let x = esbmc::any_u32();
    let e = [Some(&x), None];
    let p = unsafe { (&raw const e[0]).byte_add(8) };
    assert!(unsafe { p.read() }.is_none());
    let q = &raw const e as *const *const u32;
    assert!(unsafe { q.add(1).read() }.is_null());
    assert!(unsafe { *q.read() } == x ^ 1);
}
