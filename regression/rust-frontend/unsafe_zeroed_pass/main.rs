use std::mem;

#[derive(PartialEq)]
struct Pair {
    a: u8,
    b: i64,
    c: bool,
}

fn main() {
    let n = esbmc::any_u32();
    let mut x: u32 = n;
    x = unsafe { mem::zeroed() };
    assert!(x == 0);
    let i: i16 = unsafe { mem::zeroed() };
    assert!(i == 0);
    let b: bool = unsafe { mem::zeroed() };
    assert!(!b);
    let f: f64 = unsafe { mem::zeroed() };
    assert!(f == 0.0 && f.is_sign_positive());
    let p: *const u8 = unsafe { mem::zeroed() };
    assert!(p.is_null());
    let s: Pair = unsafe { mem::zeroed() };
    assert!(s == Pair { a: 0, b: 0, c: false });
    let t: (u8, u16) = unsafe { mem::zeroed() };
    assert!(t.0 == 0 && t.1 == 0);
    let a: [u8; 4] = unsafe { mem::zeroed() };
    assert!(a[0] == 0 && a[3] == 0);
}
