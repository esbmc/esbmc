// The tag is a niche of a bool, or of the tag of another enum.
#[derive(PartialEq)]
enum Side {
    Left = -1,
    Right = 1,
}
enum F {
    A(u8, bool),
    B(u8),
    C,
}
enum G {
    A(u8, Side),
    B(u8),
}

fn main() {
    let x = esbmc::any_u8();
    let f = [F::B(x), F::C, F::A(5, x > 7)];
    let byte = unsafe { (&raw const f[1]).cast::<u8>().read() };
    assert!(byte == 4);
    assert!(matches!(f[0], F::B(y) if y == x));
    assert!(matches!(f[2], F::A(5, b) if b == (x > 7)));
    let g = if x > 9 { G::B(x) } else { G::A(1, Side::Left) };
    match g {
        G::A(n, side) => assert!(x <= 9 && n == 1 && side != Side::Right),
        G::B(y) => assert!(x > 9 && y == x),
    }
}
