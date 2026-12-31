use std::mem::transmute;

fn low(x: u8) -> u8 {
    x & 15
}

fn high(x: u8) -> u8 {
    x >> 4
}

fn main() {
    let x = esbmc::any_u8();
    let pointer = if x < 100 { low as *const () } else { high as *const () };
    let f = unsafe { transmute::<*const (), fn(u8) -> u8>(pointer) };
    assert!(f(x) != 9);
}
