use std::rc::Rc;

fn main() {
    let b: Box<dyn Fn() -> u8> = Box::new(|| 3);
    let r: Rc<dyn Fn() -> u8> = Rc::from(b);
    assert!(r() == 3);
}
