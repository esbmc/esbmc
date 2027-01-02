use std::mem::transmute;

#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair(u8, bool);

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    esbmc::assume(y < 3);
    let p: [Pair; 2] = unsafe { transmute(Word { bytes: [x, 1, x, y] }) };
    assert!(p[0].1);
}
