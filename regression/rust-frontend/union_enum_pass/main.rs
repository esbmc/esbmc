#[repr(u8)]
#[derive(Clone, Copy, PartialEq)]
enum Level {
    Low = 1,
    High = 4,
}

union Bits {
    level: Level,
    byte: u8,
}

fn main() {
    let byte = esbmc::any_u8();
    esbmc::assume(byte == 1 || byte == 4);
    let b = Bits { byte };
    let level = unsafe { b.level };
    assert!(level as u8 == byte);
    assert!((level == Level::High) == (byte == 4));
}
