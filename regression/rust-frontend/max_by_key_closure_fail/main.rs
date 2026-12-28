fn main() {
    let target = esbmc::any_i8() as i32;
    let near = [3i32, -7, 5]
        .iter()
        .min_by_key(|w| (**w - target).abs())
        .copied()
        .unwrap();
    assert!(near != -7);
}
