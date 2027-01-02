#[repr(C)]
#[derive(Clone, Copy)]
struct Parts {
    low: u8,
    high: u8,
    rest: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union Register {
    raw: u32,
    parts: Parts,
    pairs: [(u8, u8); 2],
}

fn main() {
    let v = esbmc::any_u32();
    let r = Register { raw: v };
    unsafe {
        assert!(r.parts.high as u32 == v >> 8 & 0xff);
        assert!(r.parts.rest as u32 == v >> 16);
    }
}
