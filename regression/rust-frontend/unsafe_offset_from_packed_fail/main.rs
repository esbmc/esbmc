#[repr(C, packed)]
#[derive(Clone, Copy)]
struct P {
    a: u8,
    b: u32,
}

fn main() {
    let a = [P { a: 1, b: 2 }; 4];
    let p = a.as_ptr();
    let q = p.wrapping_byte_add(8);
    let d = unsafe { q.offset_from(p) };
    assert!(d == 1);
}
