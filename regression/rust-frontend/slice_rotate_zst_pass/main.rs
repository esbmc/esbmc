fn main() {
    let k = usize::from(esbmc::any_u8());
    let mut a = [(); 1 << 40];
    a.rotate_left(k);
    assert!(a.len() == 1 << 40);
}
