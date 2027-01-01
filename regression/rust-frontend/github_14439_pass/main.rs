// `Box::clone` of an array copies it in core's `CopySpec::clone_one`.
fn main() {
    let x = esbmc::any_u32();
    let a: Box<[u32; 2]> = Box::new([x, 7]);
    let mut b = a.clone();
    assert!(b[0] == x && b[1] == 7);
    b[1] = 8;
    assert!(a[1] == 7);
}
