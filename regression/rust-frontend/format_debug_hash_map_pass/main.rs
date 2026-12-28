use std::collections::HashMap;

fn main() {
    assert!(format!("{:?}", HashMap::from([(1u8, true)])) == "{1: true}");
    let map = HashMap::from([(1u8, true), (2, false)]);
    let s = format!("{map:?}");
    assert!(s == "{1: true, 2: false}" || s == "{2: false, 1: true}");
}
