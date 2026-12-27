use std::collections::HashMap;

// esbmc-oracle: random hasher
fn main() {
    let removed = esbmc::any_bool();
    let mut m = HashMap::from([(1u8, 10u64)]);
    let p: *mut u64 = m.get_mut(&1).unwrap();
    if removed {
        m.remove(&1);
    }
    m.insert(2, 20);
    if !removed {
        unsafe { *p = 99 };
        assert!(m[&1] == 99);
    }
    assert!(m[&2] == 20);
}
