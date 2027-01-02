use std::mem::transmute;

#[repr(C)]
struct Pair {
    a: u8,
    b: bool,
}

fn main() {
    let x = esbmc::any_u8();
    let p = unsafe { transmute::<[u8; 6], [Pair; 3]>([x, 1, 9, 0, 9, x & 1]) };
    assert!(p[0].a == x && p[0].b && p[1].a == 9 && !p[1].b);
    assert!(p[2].b == (x % 2 == 1));
}
