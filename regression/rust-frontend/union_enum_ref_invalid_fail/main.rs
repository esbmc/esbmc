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
    let b = Bits { byte: esbmc::any_u8() };
    let level = unsafe { *&raw const b.level };
    assert!(level as u8 >= 1);
}
