union Bits {
    bytes: [u8; 5],
    half: u16,
}

fn main() {
    let b = Bits { half: esbmc::any_u16() };
    let _ = &b;
}
