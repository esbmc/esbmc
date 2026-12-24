fn main() {
    let e = [Some(true), None];
    let p = unsafe { (&raw const e[0]).byte_add(1) };
    assert!(unsafe { p.read() }.is_none());
}
