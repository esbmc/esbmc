use std::collections::BTreeMap;

fn main() {
    let map = BTreeMap::from([(2u8, true), (1, false)]);
    assert!(format!("{:?}", map.keys()) == "[1, 2]");
    let s = format!("{:?}", map.iter());
    assert!(s == "[(1, false), (2, true)]");
}
