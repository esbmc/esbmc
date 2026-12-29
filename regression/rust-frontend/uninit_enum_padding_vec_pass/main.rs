#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let mut x = Vec::with_capacity(2);
    x.push(Some(Padded { a: 1, b: 2 }));
    x.push(Some(Padded { a: 3, b: 2 }));
    let Some(ref r) = x[1] else { return };
    let p = &raw const *r as *const u8;
    let v = unsafe { *p.add(2) };
    assert!(v == 2);
}
