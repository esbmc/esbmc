use std::mem::{align_of_val, size_of_val};

struct Padded {
    a: u8,
    b: u32,
}

fn size_of_arg<T>(value: &T) -> usize {
    size_of_val(value)
}

fn main() {
    let x: u32 = 5;
    let p = Padded { a: 1, b: 2 };
    let t = (1u8, 2u64);
    let arr = [0u16; 5];
    assert!(size_of_val(&x) == 4);
    assert!(size_of_val(&p) == 8);
    assert!(size_of_val(&p.a) == 1);
    assert!(size_of_val(&t) == 16);
    assert!(align_of_val(&t) == 8);
    assert!(align_of_val(&p) == 4);
    assert!(size_of_val(&arr) == 10);
    assert!(size_of_arg(&p) == 8);
    assert!(size_of_arg(&x) == 4);
}
