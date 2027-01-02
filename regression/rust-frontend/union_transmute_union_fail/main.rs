use std::mem::transmute;

#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

#[derive(Clone, Copy)]
union View {
    halves: [u16; 2],
}

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let v: View = unsafe { transmute(Word { bytes: [x, 7, y, 1] }) };
    assert!(unsafe { v.halves[1] } != 511);
}
