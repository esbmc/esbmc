use std::mem::size_of_val;

struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let p = Padded { a: 1, b: 2 };
    // 5 is the sum of the fields; the padded layout is 8 bytes.
    assert!(size_of_val(&p) == 5);
}
