use std::collections::HashMap;

fn main() {
    let m = HashMap::from([(1u8, 5u8), (2, 6)]);
    let p = &m as *const HashMap<u8, u8>;
    let mut sum = 0;
    for v in unsafe { &*p }.values() {
        sum += v;
    }
    assert!(sum == 11);
    assert!(m.len() == 2);
}
