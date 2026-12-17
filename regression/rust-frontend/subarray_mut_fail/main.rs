fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut m = a;
    if let [_, rest @ .., _] = &mut m {
        *rest = [7, 8];
    }
    assert!(m[1] != 7);
}
