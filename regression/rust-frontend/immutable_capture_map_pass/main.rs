use std::collections::HashMap;
fn main() {
    let mut map = HashMap::new();
    map.insert(1u8, 2u8);
    let map = map;
    let mut n = 0u8;
    let mut f = move || {
        let p = &raw mut n;
        unsafe { *p += 1 };
        map.values().sum::<u8>() + n
    };
    assert!(f() == 3);
}
