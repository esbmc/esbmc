union Bits {
    some: Option<std::num::NonZeroU8>,
    byte: u8,
}

fn main() {
    let b = Bits { byte: esbmc::any_u8() };
    let _ = &b;
}
