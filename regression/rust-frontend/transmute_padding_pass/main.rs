use std::mem::transmute;

struct From {
    a: u32,
    b: u16,
}

struct To {
    a: u32,
    b: u16,
}

fn main() {
    let (a, b) = (esbmc::any_u32(), esbmc::any_u16());
    let to = unsafe { transmute::<From, To>(From { a, b }) };
    assert!(to.a == a && to.b == b);
}
