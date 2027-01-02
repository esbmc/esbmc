#[repr(C)]
struct Pair {
    a: u32,
    b: u8,
}

extern "C" {
    fn sum(p: &Pair, by_value: Pair, scale: &[u16; 2]) -> i8;
}

fn main() {
    let p = Pair { a: 5, b: 6 };
    let scale = [1, 2];
    let s = unsafe { sum(&p, Pair { a: 1, b: 2 }, &scale) };
    assert!(p.a == 5 && p.b == 6);
    assert!(scale[1] == 2);
    assert!(s >= -128);
}
