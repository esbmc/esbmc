union Bits {
    some: std::num::NonZeroU8,
    byte: u8,
}

fn main() {
    let byte = esbmc::any_u8();
    let b = Bits { byte };
    assert!(unsafe { b.some.get() } == byte);
}
