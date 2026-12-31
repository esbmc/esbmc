use std::collections::BTreeMap;

fn main() {
    assert!(format!("{:?}", BTreeMap::from([(1u8, 0.5f32)])) == "{1: 0.5}");
}
