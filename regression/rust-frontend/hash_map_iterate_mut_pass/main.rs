use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, 10u8), (2, 20)]);
    for (k, v) in &mut m {
        *v += *k;
    }
    assert!(m[&1] == 11 && m[&2] == 22);
}
