fn main() {
    let n = esbmc::any_u8();
    dbg!();
    assert!(dbg!(n, f32::from(n)) == (n, f32::from(n)));
}
