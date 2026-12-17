fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut m = a;
    if let [_, rest @ .., _] = &mut m {
        assert!(rest[0] == a[1]);
        *rest = [7, 8];
        rest[1] += 1;
    }
    assert!(m[0] == a[0] && m[1] == 7 && m[2] == 9 && m[3] == a[3]);
}
