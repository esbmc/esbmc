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
    let raw = esbmc::any_u16();
    let b = Bits { raw };
    assert!(unsafe { b.flags.level } == (raw >> 8) as u8);
    esbmc::assume(raw & 0xff < 2);
    let flags = unsafe { b.flags };
    assert!(flags.on == (raw & 1 == 1));
}
