fn main() {
    let x = 1u32;
    let e = [Some(&x), None];
    let p = unsafe { (&raw const e[0]).byte_add(8) };
    assert!(unsafe { p.read() }.is_none());
}
