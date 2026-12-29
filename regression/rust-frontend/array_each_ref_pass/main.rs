fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let a = [x, 7, y];
    let r: [&u8; 3] = a.each_ref();
    assert!(*r[0] == x);
    assert!(*r[1] == 7);
    assert!(*r[2] == y);
    // Each reference is to the element itself, not to a copy.
    for i in 0..3 {
        assert!(std::ptr::eq(r[i], &a[i]));
    }
    let wide = a.each_ref().map(|v| *v as u16 + 1);
    assert!(wide[0] == x as u16 + 1);
    assert!(wide[2] == y as u16 + 1);
}
