// rustc moves `b` to the front: the struct is 8 bytes, not 12.
struct S {
    a: u8,
    b: u32,
    c: u8,
}
fn main() {
    let x = esbmc::any_u32();
    let mut v = Vec::new();
    for i in 0..4u8 {
        v.push(S { a: i, b: x, c: i + 1 });
    }
    assert!(core::mem::size_of::<S>() == 8);
    assert!(v[3].a == 3 && v[3].b == x && v[3].c == 4);
    let p = &raw const v[2] as *const u8;
    let b = unsafe { p.add(core::mem::offset_of!(S, b)) as *const u32 };
    assert!(unsafe { b.read() } == x);
    assert!(unsafe { p.add(core::mem::offset_of!(S, c)).read() } == 3);
}
