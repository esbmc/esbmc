use std::mem::transmute;

#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8()];
    let u = Word { bytes: [b[0], 2, 3, b[1]] };
    let w: u32 = unsafe { transmute(u) };
    assert!(w == b[0] as u32 | 2 << 8 | 3 << 16 | (b[1] as u32) << 24);
}
