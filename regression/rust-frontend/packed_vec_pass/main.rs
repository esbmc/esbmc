// Elements of a packed type are 7 bytes apart on the heap.
#[repr(C, packed)]
#[derive(Clone, Copy, PartialEq)]
struct P {
    a: u8,
    b: u32,
    c: u16,
}
fn main() {
    let x = esbmc::any_u8();
    let mut v = Vec::new();
    v.push(P { a: 1, b: 2, c: 3 });
    v.push(P { a: 4, b: 5, c: 6 });
    v.push(P { a: x, b: 7, c: 9 });
    v[2].b += u32::from(x);
    assert!(v[2].b == 7 + u32::from(x) && v[2].c == 9 && v[1].c == 6);
    let boxed = Box::new(v[2]);
    assert!(*boxed == v[2] && v[1] != v[2]);
    assert!(v.pop().unwrap().a == x && v.len() == 2);
}
