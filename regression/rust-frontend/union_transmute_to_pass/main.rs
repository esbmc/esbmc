use std::mem::transmute;

#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    // The union has a greater alignment than the array.
    let u: Word = unsafe { transmute([x, 0u8, 0, y]) };
    assert!(unsafe { u.whole } == x as u32 | (y as u32) << 24);
    let v: Word = unsafe { transmute(x as u32 + 256) };
    assert!(unsafe { v.bytes } == [x, 1, 0, 0]);
}
