use std::mem::transmute;

#[derive(Clone, Copy, PartialEq)]
enum Color {
    Red,
    Green,
    Blue,
}

fn main() {
    // rustc gives this enum one byte.
    let x = esbmc::any_u8();
    esbmc::assume(x < 3);
    let c = unsafe { transmute::<u8, Color>(x) };
    assert!((c == Color::Blue) == (x == 2));
    assert!(c as usize == x as usize);
}
