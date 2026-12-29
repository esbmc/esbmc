use std::collections::BTreeMap;

fn main() {
    assert!(format!("{:?}", BTreeMap::<u8, u8>::new()) == "{}");
    let map = BTreeMap::from([(2u8, true), (1, false)]);
    let s = format!("{map:?}");
    assert!(s == "{2: true, 1: false}");
}
