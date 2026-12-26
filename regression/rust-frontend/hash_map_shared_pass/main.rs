use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

fn main() {
    let m = Rc::new(RefCell::new(HashMap::from([(1u8, 2u8)])));
    let other = Rc::clone(&m);
    other.borrow_mut().insert(3, 4);
    assert!(m.borrow()[&3] == 4);
    let mut nested: HashMap<u8, HashMap<u8, u8>> = HashMap::new();
    nested.entry(1).or_insert_with(HashMap::new).insert(2, 3);
    assert!(nested[&1][&2] == 3);
}
