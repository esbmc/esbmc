#[repr(C)]
#[derive(Clone, Copy)]
struct Flags {
    on: bool,
    level: u8,
}

union Bits {
    flags: Flags,
    raw: u16,
}

fn main() {
    let b = Bits { raw: esbmc::any_u16() };
    let flags = unsafe { b.flags };
    assert!(flags.level as u16 <= 0xff);
}
