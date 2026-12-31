fn main() {
    let x = esbmc::any_u8();
    let mut a = [Box::new(x), Box::new(2), Box::new(3)];
    a.rotate_left(2);
    assert!(*a[0] == 3 && *a[1] == x && *a[2] == 2);
}
