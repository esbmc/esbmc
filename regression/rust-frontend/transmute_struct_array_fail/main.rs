use std::mem::transmute;

#[repr(C)]
struct Pair {
    a: u8,
    b: bool,
}

fn main() {
    let x = esbmc::any_u8();
    let p = unsafe { transmute::<[u8; 6], [Pair; 3]>([9, 1, 9, 0, 9, x]) };
    assert!(p[0].b && p[2].a == 9);
}
