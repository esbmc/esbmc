use std::cmp::{self, Ordering};

fn main() {
    let a = esbmc::any_bool();
    let b = esbmc::any_bool();
    assert!((a < b) == (!a && b));
    assert!((a <= b) == (!a || b));
    assert!((a > b) == (a && !b));
    assert!((a >= b) == (a || !b));
    assert!(!(a < a) && (a <= a) && !(a > a) && (a >= a));
    let expected = match (a, b) {
        (false, true) => Ordering::Less,
        (true, false) => Ordering::Greater,
        _ => Ordering::Equal,
    };
    assert!(a.cmp(&b) == expected);
    assert!(cmp::min(a, b) == (a && b));
    assert!(cmp::max(a, b) == (a || b));
}
