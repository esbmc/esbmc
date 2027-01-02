struct P {
    a: u8,
    b: u32,
}
fn main() {
    let mut v = vec![P { a: 1, b: 1 }, P { a: 2, b: 3 }, P { a: 4, b: 5 }];
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    let old = v[i].b;
    let p = v.remove(i);
    assert!(p.b == old && p.a < 3);
    assert!(v[i].b == old);
}
