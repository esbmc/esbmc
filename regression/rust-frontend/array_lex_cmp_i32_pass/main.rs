fn main() {
    let x = esbmc::any_i32();
    let a = [1i32, x];
    let b = [1i32, 5];
    assert!((a < b) == (x < 5));
}
