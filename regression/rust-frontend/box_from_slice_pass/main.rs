fn main() {
    let x = esbmc::any_u32();
    let a = [x, 5];
    let b: Box<[u32]> = Box::from(&a[..]);
    assert!(b.len() == 2 && b[1] == 5);
    assert!(b[0] == x);
}
