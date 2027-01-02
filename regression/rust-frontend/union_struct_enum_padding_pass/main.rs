#[repr(u8)]
#[derive(Clone, Copy)]
enum Level {
    Low,
    High,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    level: Level,
    value: u16,
}

union Bits {
    entry: Entry,
    bytes: [u8; 4],
}

fn main() {
    let value = esbmc::any_u16();
    let level = if esbmc::any_bool() { Level::High } else { Level::Low };
    let b = Bits { entry: Entry { level, value } };
    let bytes = unsafe { &*&raw const b.bytes };
    assert!(bytes[0] == level as u8);
    assert!(bytes[2] == value as u8 && bytes[3] == (value >> 8) as u8);
}
