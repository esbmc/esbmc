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
    let (low, high) = (esbmc::any_u16(), esbmc::any_u16());
    let mut w = Word { parts: ManuallyDrop::new(Parts { low, high }) };
    unsafe {
        assert!(w.raw == (high as u32) << 16 | low as u32);
        w.raw = 5;
        assert!(w.parts.low == 5);
        assert!(w.parts.high == 0);
    }
}
