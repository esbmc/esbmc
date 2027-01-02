#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let x = [Some(Padded { a: 1, b: 0x0202 }); 2];
    let Some(ref r) = x[1] else { return };
    let bytes = unsafe { core::slice::from_raw_parts(&raw const *r as *const u8, 4) };
    let v = bytes[3];
    assert!(v == 2);
}
