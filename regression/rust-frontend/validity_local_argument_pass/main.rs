use std::num::NonZero;

fn value(n: NonZero<u8>) -> u8 {
    n.get()
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x != 0);
    let mut n = NonZero::<u8>::MIN;
    unsafe { *(&raw mut n as *mut u8) = x };
    assert!(value(n) == x);
}
