fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let a = [x, y].map(|v| v as u16 + 1);
    assert!(a[0] == x as u16 + 1);
    // The second element comes from y.
    assert!(a[1] == x as u16 + 1);
}
