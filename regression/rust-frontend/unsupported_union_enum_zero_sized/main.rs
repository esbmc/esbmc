#[derive(Clone, Copy)]
enum Only {
    One,
}

union Bits {
    only: Only,
    byte: u8,
}

fn main() {
    let b = Bits { byte: esbmc::any_u8() };
    let _ = (&b, Only::One);
}
