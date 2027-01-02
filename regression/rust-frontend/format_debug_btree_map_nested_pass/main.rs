use std::collections::BTreeMap;

fn main() {
    let map = BTreeMap::from([(1u8, BTreeMap::from([((), 2u8)]))]);
    assert!(format!("{map:?}") == "{1: {(): 2}}");
    let s = format!("{map:#?}");
    assert!(s == "{\n    1: {\n        (): 2,\n    },\n}");
}
