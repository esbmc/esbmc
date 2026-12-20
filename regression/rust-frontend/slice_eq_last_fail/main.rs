fn main() {
    let v = esbmc::any_i32();
    let a = [-1i32, 0, 7];
    let b = [-1i32, 0, v];
    let x: &[i32] = &a;
    let y: &[i32] = &b;
    assert!(x == y);
}
