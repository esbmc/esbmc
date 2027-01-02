#[derive(Clone, Copy)]
union Number {
    f: f32,
    low: u8,
}

const HALVES: Number = Number { f: 1.5 };

fn main() {
    let x = esbmc::any_u8();
    let mut n = HALVES;
    n.low = x;
    assert!(unsafe { n.f } == 1.5);
}
