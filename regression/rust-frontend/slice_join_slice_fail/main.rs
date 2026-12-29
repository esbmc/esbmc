fn main() {
    let x = esbmc::any_i32();
    let sep = [0, x];
    let s = [[1], [2]].join(&sep[..]);
    assert!(s[2] >= 0);
}
