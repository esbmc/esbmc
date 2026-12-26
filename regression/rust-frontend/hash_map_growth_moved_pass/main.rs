use std::collections::HashMap;


// Moving a map does not move its entries.
fn main() {
    let mut m = HashMap::from([(0u8, 5u64)]);
    let p: *mut u64 = m.get_mut(&0).unwrap();
    let mut n = std::mem::take(&mut m);
    m.insert(0, 1);
    unsafe { *p += 1 };
    n.insert(1, 7);
    assert!(n[&0] == 6 && m[&0] == 1);
}
