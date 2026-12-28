#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let x = Padded { a: 1, b: 2 };
    let y = x;
    let p = &raw const y as *const u8;
    let v = unsafe { *p.add(2) };
    assert!(v == 2);
}
