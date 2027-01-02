#[repr(u8)]
#[derive(Clone, Copy)]
enum Level {
    Low,
    High,
}

union Bits {
    level: Level,
    byte: u8,
}

fn main() {
    let b = Bits { byte: esbmc::any_u8() };
    let _ = (&b, Level::Low, Level::High);
}
