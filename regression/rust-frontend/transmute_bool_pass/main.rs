use std::mem::transmute;

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 2);
    let y = unsafe { transmute::<u8, bool>(x) };
    assert!(y == (x == 1));
    assert!(unsafe { transmute::<bool, u8>(y) } == x);
    assert!(unsafe { transmute::<bool, i8>(!y) } == 1 - x as i8);
}
