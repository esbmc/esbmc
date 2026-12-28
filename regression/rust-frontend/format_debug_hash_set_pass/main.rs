use std::collections::HashSet;

fn main() {
    assert!(format!("{:?}", HashSet::<u8>::new()) == "{}");
    let set = HashSet::from([1u8, 2]);
    let s = format!("{set:?}");
    assert!(s == "{1, 2}" || s == "{2, 1}");
}
