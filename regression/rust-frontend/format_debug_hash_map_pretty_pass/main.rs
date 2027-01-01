use std::collections::HashMap;

fn main() {
    let map = HashMap::from([(1u8, Some(true))]);
    let s = format!("{map:#?}");
    assert!(s == "{\n    1: Some(\n        true,\n    ),\n}");
}
