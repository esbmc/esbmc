use std::collections::HashMap;

// The map holds a pointer to its entries, so moving it reads none of them.
fn main() {
    let x = esbmc::any_u8();
    let mut map: HashMap<u8, bool> = HashMap::new();
    map.insert(1, true);
    let value = map.get_mut(&1).unwrap() as *mut bool as *mut u8;
    unsafe { *value = x };
    let boxed = Box::new(map);
    let map = std::mem::ManuallyDrop::new(*boxed);
    assert!(unsafe { *value } == x);
    let _map = map;
}
