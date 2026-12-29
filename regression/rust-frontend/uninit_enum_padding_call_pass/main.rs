#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn make(a: u8) -> Option<Padded> {
    Some(Padded { a, b: 2 })
}

fn second(x: Option<Padded>, i: usize) -> u8 {
    let Some(ref r) = x else { return 2 };
    let p = &raw const *r as *const u8;
    unsafe { *p.add(i) }
}

fn main() {
    let x = make(1);
    assert!(second(x, 2) == 2);
}
