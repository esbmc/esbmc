#[derive(Clone, Copy)]
enum Shape {
    Empty,
    Square(u8),
}

union Bits {
    shape: Shape,
    bytes: [u8; 2],
}

fn main() {
    let b = Bits { bytes: [esbmc::any_u8(), 0] };
    let _ = (&b, Shape::Empty, Shape::Square(1));
}
