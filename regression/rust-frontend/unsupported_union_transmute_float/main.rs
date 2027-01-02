use std::mem::transmute;

#[derive(Clone, Copy)]
union Word {
    whole: u32,
}

#[repr(transparent)]
struct Real(f32);

fn main() {
    let w: Word = unsafe { transmute(Real(1.0)) };
    assert!(unsafe { w.whole } == 0x3f80_0000);
}
