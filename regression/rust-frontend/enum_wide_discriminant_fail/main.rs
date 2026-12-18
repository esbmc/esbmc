#[derive(Clone, Copy)]
#[repr(i128)]
enum Wide {
    A = 0,
    B = 1 << 100,
}

fn main() {
    let b = esbmc::any_bool();
    let w = if b { Wide::B } else { Wide::A };
    // B's discriminant is 2^100: with its high word dropped it would be 0.
    assert!(!b || w as i128 != 1i128 << 100);
}
