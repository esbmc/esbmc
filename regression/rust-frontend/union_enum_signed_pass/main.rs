#[repr(i16)]
#[derive(Clone, Copy, PartialEq)]
enum Step {
    Back = -2,
    Stay = 0,
    Forward = 300,
}

union Bits {
    step: Step,
    bytes: [u8; 2],
}

fn main() {
    let bytes = [esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(bytes == [0xFE, 0xFF] || bytes == [0x2C, 0x01]);
    let b = Bits { bytes };
    let step = unsafe { b.step };
    assert!((step as i32) == if bytes[0] == 0xFE { -2 } else { 300 });
}
