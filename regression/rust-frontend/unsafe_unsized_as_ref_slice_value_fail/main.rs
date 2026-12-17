fn main() {
    let a = [1u8, 2, 3];
    let p: *const [u8] = &a[1..];
    let r = unsafe { p.as_ref().unwrap() };
    // The slice starts at the second element.
    assert!(r[0] == 1);
}
