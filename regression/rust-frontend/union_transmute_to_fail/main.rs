use std::mem::transmute;

#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let u: Word = unsafe { transmute([x, 0u8, 0, y]) };
    assert!(unsafe { u.whole } <= 0x7fff_ffff);
}
