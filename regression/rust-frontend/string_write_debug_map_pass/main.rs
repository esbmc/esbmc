use std::collections::BTreeMap;
use std::fmt::Write;

fn main() {
    let mut s = String::from("m");
    write!(s, "={:?};", BTreeMap::from([(1u8, 2u8)])).unwrap();
    assert!(s == "m={1: 2};");
}
