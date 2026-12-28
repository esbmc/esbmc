fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let max = a.iter().enumerate().max_by_key(|(_, x)| **x).unwrap().0;
    // Wrong when the two are equal.
    assert!(max == usize::from(a[1] > a[0]));
}
