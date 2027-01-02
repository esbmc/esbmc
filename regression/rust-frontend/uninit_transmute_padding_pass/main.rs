use std::mem::transmute;

#[repr(C)]
struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let p = unsafe { transmute::<u64, Padded>(0x0807_0605_0403_0201) };
    let bytes = (&raw const p).cast::<u8>();
    assert!(
        unsafe { *bytes } == 1 && unsafe { *bytes.add(5) } == 6 && p.a == 1 && p.b == 0x0807_0605
    );
}
