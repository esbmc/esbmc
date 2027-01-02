use std::mem::transmute;

#[repr(u8)]
#[derive(Clone, Copy)]
enum Level {
    Low = 1,
    High = 4,
}

#[derive(Clone, Copy)]
union Code {
    byte: u8,
    level: Level,
}

fn main() {
    let byte = esbmc::any_u8();
    esbmc::assume(byte >= 3 && byte < 5);
    let _level: Level = unsafe { transmute(Code { byte }) };
}
