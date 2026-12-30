fn main() {
    let k = usize::from(esbmc::any_u8());
    esbmc::assume(k <= 3);
    let mut a = [Some(1u8), None, Some(3)];
    a.rotate_right(k);
    assert!(a[0] != Some(3));
}
