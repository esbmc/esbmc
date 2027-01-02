#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let x = Some(Padded { a: 1, b: 2 });
    let y = x;
    let Some(ref r) = y else { return };
    let q = &raw const *r as *const u8;
    let v = unsafe { *q.add(2) };
    assert!(v <= 2);
}
