fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let [first, middle, _] = a;
    assert!(first == a[0]);
    assert!(middle != a[2]);
}
