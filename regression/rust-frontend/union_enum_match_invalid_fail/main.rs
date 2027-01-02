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
    let n = unsafe {
        match b {
            Bits { level: Level::Low } => 1,
            Bits { level: Level::High } => 4,
        }
    };
    assert!(n == 1 || n == 4);
}
