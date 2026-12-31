fn same(x: &[u8], y: &[u8]) -> bool {
    x == y
}

fn main() {
    let v = esbmc::any_u8();
    let a = [1u8, 2, 3];
    let b = [1u8, v, 3];
    assert!(same(&a, &b) == (v == 2));
    assert!((&a[..] != &b[..]) == (v != 2));
}
