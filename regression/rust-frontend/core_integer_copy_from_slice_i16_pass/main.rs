fn main() {
    let w = [esbmc::any_i16(), 7, -3];
    let mut v = [0i16; 3];
    v.copy_from_slice(&w);
    assert!(v[0] == w[0] && v[1] == 7 && v[2] == -3);
}
