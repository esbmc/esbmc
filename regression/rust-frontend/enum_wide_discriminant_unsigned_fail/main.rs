#[derive(Clone, Copy)]
#[repr(u128)]
enum Wide {
    A = 1,
    B = u128::MAX,
}

fn main() {
    let b = esbmc::any_bool();
    let w = if b { Wide::B } else { Wide::A };
    // u128::MAX is not 2^64 - 1: a 64-bit discriminant would make this hold.
    assert!(w as u128 != u128::MAX);
}
