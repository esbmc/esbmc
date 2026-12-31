fn main() {
    let x = esbmc::any_u8();
    let mut a = [Box::new(x), Box::new(2), Box::new(3)];
    a.rotate_right(1);
    assert!(*a[1] != 9);
}
