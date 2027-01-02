use std::mem::transmute;

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 2);
    let y = unsafe { transmute::<u8, bool>(x) };
    assert!(y);
}
