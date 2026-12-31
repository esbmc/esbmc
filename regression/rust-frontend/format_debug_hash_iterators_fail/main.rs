use std::collections::{HashMap, HashSet};

fn main() {
    let map = HashMap::from([(1u8, true)]);
    assert!(format!("{:?}", map.keys()) == "[1]");
    assert!(format!("{:?}", map.values()) == "[true]");
    assert!(format!("{:?}", HashSet::from([3u8]).iter()) == "[3]");
    let mut iter = map.iter();
    assert!(format!("{iter:?}") == "[(1, true)]");
    iter.next();
    let s = format!("{iter:?}");
    assert!(s == "[(1, true)]");
}
