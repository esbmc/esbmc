use std::collections::HashMap;

fn main() {
    let m = HashMap::from([(1u8, ()), (2, ())]);
    let first = *m.keys().next().unwrap();
    assert!(first == 1);
}
