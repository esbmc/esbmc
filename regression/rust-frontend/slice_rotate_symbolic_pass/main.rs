fn main() {
    let k = usize::from(esbmc::any_u8());
    let i = usize::from(esbmc::any_u8());
    esbmc::assume(k <= 4 && i < 4);
    let a = [Some(1u8), None, Some(3), Some(4)];
    let mut b = a;
    b.rotate_left(k);
    assert!(b[i] == a[(i + k) % 4]);
}
