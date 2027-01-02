#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let a = [0u32; 65537];
    let b = unsafe { core::mem::transmute::<[u32; 65537], [Padded; 65537]>(a) };
    assert!(b[0].a == 0);
}
