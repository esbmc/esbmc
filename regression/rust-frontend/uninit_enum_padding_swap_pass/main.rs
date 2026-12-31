#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let mut x = Some(Padded { a: 1, b: 2 });
    let mut y = Some(Padded { a: 3, b: 4 });
    std::mem::swap(&mut x, &mut y);
    let Some(ref r) = x else { return };
    let p = &raw const *r as *const u8;
    let v = unsafe { *p.add(2) };
    assert!(v == 4);
}
