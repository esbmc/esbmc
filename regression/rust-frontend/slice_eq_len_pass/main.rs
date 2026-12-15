fn main() {
    let a = [4u16, 5, 6];
    let b = [4u16, 5];
    let e: [u16; 0] = [];
    let x: &[u16] = &a;
    let y: &[u16] = &b;
    let z: &[u16] = &e;
    assert!(x != y);
    assert!(y != x);
    assert!(z == z);
    assert!(z != y);
}
