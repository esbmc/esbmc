#[repr(C)]
struct S {
    a: u32,
    b: u8,
    c: u32,
}

fn main() {
    let s = S { a: 1, b: 2, c: 3 };
    let p = &raw const s.b;
    let mut t = [0u8; 4];
    unsafe { std::ptr::copy_nonoverlapping(p, t.as_mut_ptr(), 4) };
    let x = t[1];
    assert!(x == x);
    let _ = (s.a, s.c);
}
