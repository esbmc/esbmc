#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let x = Some(Padded { a: 1, b: 2 });
    let Some(ref r) = x else { return };
    let p = &raw const *r as usize as *const u8;
    let v = unsafe { *p.add(2) };
    assert!(v == 2);
}
