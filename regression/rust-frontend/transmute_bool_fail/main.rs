use std::mem::transmute;

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 3);
    let y = unsafe { transmute::<u8, bool>(x) };
    assert!(y || !y);
}
