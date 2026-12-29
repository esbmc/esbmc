fn main() {
    let a = [1u8, 2, 3];
    let p = &a[..] as *const [u8];
    let q = &a[..2] as *const [u8];
    assert!(p != q);
}
