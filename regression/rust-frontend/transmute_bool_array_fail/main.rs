use std::mem::transmute;

fn main() {
    let x = [0, 1, 0, esbmc::any_u8()];
    let y = unsafe { transmute::<[u8; 4], [bool; 4]>(x) };
    assert!(y[1]);
}
