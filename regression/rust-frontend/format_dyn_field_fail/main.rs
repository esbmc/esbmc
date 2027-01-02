use std::fmt::Debug;
use std::rc::Rc;

#[derive(Debug)]
struct Record {
    value: Box<dyn Debug>,
    shared: Rc<dyn Debug>,
}
fn main() {
    let record = Record {
        value: Box::new('c'),
        shared: Rc::new(1u8),
    };
    let text = format!("{record:?}");
    assert!(text == "Record { value: 1, shared: 'c' }");
}
