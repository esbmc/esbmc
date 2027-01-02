// The lowered type of an element may need more alignment than rustc's.
fn main() {
    let b = esbmc::any_bool();
    let mut v = vec![Some(b), None];
    v.push(Some(!b));
    assert!(v[0] == Some(b) && v[1].is_none() && v[2] == Some(!b));
}
