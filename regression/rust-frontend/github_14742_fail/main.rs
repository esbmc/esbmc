#[repr(C)]
struct S {
    a: u32,
    b: u8,
    c: u32,
}

fn main() {
    let s = S { a: 1, b: 2, c: 3 };
    let p = &raw const s.b;
    let x = unsafe { *p.add(1) };
    assert!(x == x);
    let _ = (s.a, s.c);
}
