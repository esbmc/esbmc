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
    let (x, b) = (esbmc::any_u8(), esbmc::any_bool());
    let u: Word = unsafe { transmute([Pair(1, b), Pair(x, true)]) };
    assert!(unsafe { u.whole } == 1 | (b as u32) << 8 | (x as u32) << 16 | 1 << 24);
    let p: [Pair; 2] = unsafe { transmute(u) };
    assert!(p[0].1 == b && p[1].0 == x);
}
