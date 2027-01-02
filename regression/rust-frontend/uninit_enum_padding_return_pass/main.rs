#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn make(a: u8) -> Option<Padded> {
    Some(Padded { a, b: 2 })
}

fn main() {
    let x = make(1);
    let Some(ref r) = x else { return };
    let p = &raw const *r as *const u8;
    assert!(unsafe { *p.add(2) } == 2);
}
