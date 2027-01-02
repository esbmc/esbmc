use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, ()), (2, ())]);
    let before = m.keys().position(|k| *k == 1) < m.keys().position(|k| *k == 2);
    m.insert(3, ());
    let after = m.keys().position(|k| *k == 1) < m.keys().position(|k| *k == 2);
    assert!(before == after);
}
