#[repr(C, packed)]
struct P {
    a: u8,
    b: u32,
}
fn main() {
    let x = esbmc::any_u8();
    let mut v = Vec::new();
    v.push(P { a: 1, b: 2 });
    v.push(P { a: 3, b: 4 });
    v.push(P {
        a: x,
        b: u32::from(x),
    });
    assert!(v[0].a == 1 && v[1].b == 4);
    assert!(v[2].a != 77 || v[2].b != 77);
}
