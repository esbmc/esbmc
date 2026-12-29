fn main() {
    let a: [u32; 4] = [1, 3, 5, 7];
    let x = esbmc::any_u32();
    match a.binary_search(&x) {
        Ok(i) => assert!(a[i] == x),
        Err(i) => {
            assert!(i <= 4);
            assert!(i == 0 || a[i - 1] < x);
            assert!(i == 4 || a[i] > x);
        }
    }
    assert!(a.binary_search(&5) == Ok(2));
    assert!(a.binary_search(&4) == Err(2));
}
