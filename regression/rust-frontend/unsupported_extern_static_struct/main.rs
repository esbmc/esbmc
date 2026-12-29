#[repr(C)]
struct Pair {
    a: u8,
    b: u8,
}

extern "C" {
    static PAIR: Pair;
}

fn main() {
    let p = unsafe { &PAIR };
    assert!(p.a == p.a);
}
