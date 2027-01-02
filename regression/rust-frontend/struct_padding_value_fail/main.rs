#[derive(Clone, Copy)]
struct P {
    a: u8,
    b: u32,
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u32();
    let s = [P { a: x, b: y }, P { a: x, b: y.wrapping_add(1) }];
    let p = &raw const s[0];
    let v = unsafe { *p.add(1) };
    assert!(v.b == y);
}
