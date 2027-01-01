fn main() {
    let x = esbmc::any_u8();
    let mut a = [Box::new(x), Box::new(2), Box::new(3)];
    a.rotate_left(1);
    let last: *const u8 = &*a[2];
    assert!(unsafe { *last } == x && *a[0] == 2 && *a[1] == 3);
}
