use std::collections::HashSet;

fn main() {
    let set = HashSet::from([(1u8, true)]);
    let s = format!("{set:#?}");
    assert!(s == "{\n    (\n        1,\n        true,\n    ),\n}");
}
