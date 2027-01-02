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

fn set(level: &mut Level) {
    *level = match *level {
        Level::Low => Level::High,
        Level::High => Level::Low,
    };
}

fn main() {
    let high = esbmc::any_bool();
    let mut b = Bits { level: if high { Level::High } else { Level::Low } };
    set(unsafe { &mut b.level });
    assert!(unsafe { b.byte } == if high { 1 } else { 4 });
}
