#[derive(Clone, Copy)]
struct Pair {
    a: u8,
    b: u32,
}

fn main() {
    let x = esbmc::any_u32();
    let b: Box<[Pair]> = Box::from(&[Pair { a: 1, b: x }, Pair { a: 2, b: 3 }][..]);
    assert!(b[0].a == 1 && b[1].b == 3);
    assert!(b[0].b != x);
}
