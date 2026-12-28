use std::collections::BTreeMap;

fn main() {
    assert!(format!("{:?}", BTreeMap::from([(1u8, 2u8)])) == "{1: 2}");
}
