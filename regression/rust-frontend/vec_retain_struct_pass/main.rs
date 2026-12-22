struct P {
    a: u8,
    b: u32,
}
fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u32());
    let mut v = vec![P { a: 0, b: 1 }, P { a: x, b: y }];
    v.retain(|p| p.a != 0);
    if x != 0 {
        assert!(v.len() == 1 && v[0].a == x && v[0].b == y);
    } else {
        assert!(v.is_empty());
    }
}
