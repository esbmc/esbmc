#[repr(u8)]
#[derive(Clone, Copy, PartialEq)]
enum Level {
    Low = 1,
    High = 4,
}

#[derive(Clone, Copy)]
union Bits {
    level: Level,
    byte: u8,
}

fn main() {
    let byte = esbmc::any_u8();
    let b = Bits { byte };
    let mut c = b;
    assert!(unsafe { c.byte } == byte);
    c.level = Level::High;
    assert!(unsafe { c.byte } == 4);
    assert!(unsafe { b.byte } == byte);
}
