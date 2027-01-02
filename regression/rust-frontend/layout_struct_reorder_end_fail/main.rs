struct S {
    a: u8,
    b: u32,
    c: u8,
}
fn main() {
    let s = S { a: 1, b: 2, c: 3 };
    let p = &raw const s as *const u8;
    let x = unsafe { p.add(8).read() };
    assert!(x == x);
    assert!(s.a == 1 && s.b == 2 && s.c == 3);
}
