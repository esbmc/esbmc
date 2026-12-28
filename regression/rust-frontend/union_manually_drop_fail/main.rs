use std::mem::ManuallyDrop;

#[repr(C)]
struct Parts {
    low: u16,
    high: u16,
}

#[repr(C)]
union Word {
    raw: u32,
    parts: ManuallyDrop<Parts>,
}

fn main() {
    let w = Word { raw: esbmc::any_u32() };
    unsafe {
        assert!(w.parts.low as u32 == w.raw & 0xffff);
        assert!(w.parts.high as u32 == w.raw & 0xffff);
    }
}
