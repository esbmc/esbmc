use std::mem::transmute;

struct Mixed {
    b: bool,
    a: u16,
    c: bool,
}

fn main() {
    let (b, c) = (esbmc::any_bool(), esbmc::any_bool());
    let [x] = unsafe { transmute::<Mixed, [u32; 1]>(Mixed { b, a: 0x0A0B, c }) };
    // rustc may order the fields by size; both ways must agree on the order.
    let m = unsafe { transmute::<u32, Mixed>(x) };
    assert!(m.b == b && m.c == c && m.a == 0x0A0B);
}
