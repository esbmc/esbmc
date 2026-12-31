// The address of a zero-sized field is not the end of the field before it.
#[repr(C)]
struct Middle {
    a: u8,
    b: [u32; 0],
    c: u8,
}

fn main() {
    let m = Middle { a: 1, b: [], c: 2 };
    let start = &raw const m as usize;
    assert!(m.a == 1 && m.c == 2);
    assert!(&raw const m.b as usize - start == 1);
}
