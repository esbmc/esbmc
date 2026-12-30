fn main() {
    let n = usize::from(esbmc::any_u8());
    esbmc::assume(n == 2 || n == 3);
    let mut a = [true, false, false];
    a[..n].rotate_right(1);
    assert!(a[1] == (n == 3));
}
