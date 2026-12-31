use std::collections::BTreeSet;

fn main() {
    let set = BTreeSet::from([2u8, 1, 2]);
    let s = format!("{set:?}");
    assert!(s == "[1, 2]");
}
