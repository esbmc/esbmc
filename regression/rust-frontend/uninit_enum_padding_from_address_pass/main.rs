#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let mut x = [0u16; 3];
    let p = (&raw mut x as usize) as *mut Option<Padded>;
    unsafe { *p = Some(Padded { a: 1, b: 2 }) };
    let v = x[2];
    assert!(v == 2);
}
