use std::collections::HashMap;
use std::sync::Mutex;

fn main() {
    let shared = Mutex::new(HashMap::from([(1u8, 2u8)]));
    shared.lock().unwrap().insert(9, 3);
    assert!(shared.lock().unwrap().len() == 2);
}
