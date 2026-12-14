union Bits {
    small: u8,
    wide: u16,
}

fn main() {
    let b = Bits { wide: esbmc::any_u16() };
    let _ = &b;
}
