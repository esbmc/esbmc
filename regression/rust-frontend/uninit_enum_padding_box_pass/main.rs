#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let x = Box::new((7u32, Some(Padded { a: 1, b: 2 })));
    let Some(ref r) = x.1 else { return };
    let p = &raw const *r as *const u8;
    let v = unsafe { *p.add(2) };
    assert!(v == 2);
}
