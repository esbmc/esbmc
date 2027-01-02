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
    let flags = Flags { on: esbmc::any_bool(), level: esbmc::any_u8() };
    let b = Bits { flags };
    unsafe { assert!(b.raw < 0x200) };
}
