use std::collections::HashSet;

fn main() {
    assert!(format!("{:?}", HashSet::from([1u8])) == "{1}");
}
