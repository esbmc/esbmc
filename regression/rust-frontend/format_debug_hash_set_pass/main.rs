use std::collections::HashSet;

fn main() {
    assert!(format!("{:?}", HashSet::<u8>::new()) == "{}");
    let s = format!("{:?}", HashSet::from([1u8]));
    assert!(s == "{1}");
}
