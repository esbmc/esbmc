use std::num::NonZeroI16;

union Bits {
    value: NonZeroI16,
    bytes: [u8; 2],
}

fn main() {
    let bytes = [esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(bytes[0] != 0 || bytes[1] != 0);
    let b = Bits { bytes };
    let value = unsafe { b.value };
    assert!(value.get() != 0);
    assert!(value.get() == i16::from_le_bytes(bytes));
}
