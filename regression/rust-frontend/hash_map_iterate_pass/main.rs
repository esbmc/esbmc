use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, 10u8), (2, 20)]);
    let mut sum = 0;
    for (k, v) in &m {
        assert!(*v == *k * 10);
        sum += *v;
    }
    assert!(sum == 30);
    m.insert(4, 40);
    assert!(m.keys().count() == 3);
}
