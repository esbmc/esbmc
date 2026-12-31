// `max_by_key` returns the last of several maxima, `min_by_key` the first minimum.
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let max = a.iter().enumerate().max_by_key(|(_, x)| **x).unwrap().0;
    let min = a.iter().enumerate().min_by_key(|(_, x)| **x).unwrap().0;
    assert!(max == usize::from(a[1] >= a[0]));
    assert!(min == usize::from(a[1] < a[0]));
}
