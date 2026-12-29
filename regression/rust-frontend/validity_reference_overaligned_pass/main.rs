#[repr(align(16))]
struct Aligned(u32);
struct Outer {
    _unit: (),
    x: u32,
    aligned: Aligned,
}

fn main() {
    let outer = Outer { _unit: (), x: 1, aligned: Aligned(2) };
    let r = &outer.aligned;
    let p = &raw const r;
    let t = unsafe { *p };
    assert!(t.0 == 2 && outer.x == 1);
}
