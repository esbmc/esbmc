fn main() {
    let x = esbmc::any_u32();
    let a: Box<[u32; 2]> = Box::new([x, 7]);
    let b = a.clone();
    assert!(b[0] != x);
}
