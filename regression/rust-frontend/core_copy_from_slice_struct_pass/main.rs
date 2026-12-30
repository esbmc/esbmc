#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let x = esbmc::any_u32();
    let mut to = [Padded { a: 0, b: 0 }; 3];
    to[1..].copy_from_slice(&[Padded { a: 1, b: x }, Padded { a: 2, b: 3 }]);
    assert!(to[0].a == 0 && to[0].b == 0);
    assert!(to[1].a == 1 && to[1].b == x);
    assert!(to[2].a == 2 && to[2].b == 3);
}
