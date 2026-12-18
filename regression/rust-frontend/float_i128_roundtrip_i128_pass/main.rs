fn main() {
    let y = esbmc::any_i32() as i128;
    esbmc::assume(y > -(1i128 << 24) && y < (1i128 << 24));
    assert!((y as f32) as i128 == y);
}
