#[repr(u8, align(4))]
#[derive(Clone, Copy)]
enum Level {
    Low = 1,
    High = 4,
}

union Bits {
    level: Level,
    bytes: [u8; 4],
}

fn main() {
    let level = if esbmc::any_bool() { Level::High } else { Level::Low };
    let b = Bits { level };
    let bytes = unsafe { &*&raw const b.bytes };
    assert!(bytes[3] == 0 || bytes[3] != 0);
}
