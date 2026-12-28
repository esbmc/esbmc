use std::collections::HashMap;

fn main() {
    let mut map = HashMap::from([(1u8, ()), (2, ())]);
    let first = format!("{map:?}");
    assert!(format!("{map:?}") == first);
    map.remove(&2);
    let s = format!("{map:?}");
    assert!(s == "{1: ()}");
}
