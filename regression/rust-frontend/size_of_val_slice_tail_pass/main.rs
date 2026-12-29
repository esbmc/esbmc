use std::mem::{align_of_val, size_of_val};

#[allow(dead_code)]
struct S<T: ?Sized> {
    a: u16,
    c: u8,
    b: T,
}
#[allow(dead_code)]
struct Outer<T: ?Sized> {
    w: u32,
    v: u8,
    inner: S<T>,
}

fn main() {
    let x = Outer { w: 7, v: 9, inner: S { a: 1, c: 2, b: [3u8; 4] } };
    let y = Outer { w: 7, v: 9, inner: S { a: 1, c: 2, b: [3u8; 8] } };
    let long = esbmc::any_bool();
    let o: &Outer<[u8]> = if long { &y } else { &x };
    assert!(o.inner.b.len() == if long { 8 } else { 4 });
    assert!(size_of_val(&o.inner) == if long { 12 } else { 8 });
    assert!(align_of_val(o) == 4 && align_of_val(&o.inner) == 2);
    assert!(size_of_val(o) == if long { 20 } else { 16 });
}
