#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

const K: Option<Padded> = Some(Padded { a: 1, b: 2 });

fn main() {
    let r: &'static Option<Padded> = &K;
    let Some(value) = r else { return };
    let p = &raw const *value as *const u8;
    let v = unsafe { *p.add(2) };
    assert!(v == 2);
}
