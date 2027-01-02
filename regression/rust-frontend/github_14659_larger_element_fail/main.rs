// The lowered type of an element may need more alignment than rustc's.
fn main() {
    let b = esbmc::any_bool();
    let mut v = vec![Some(b), None];
    v.push(Some(!b));
    assert!(v[2] == v[0], "the last element is the first");
}
