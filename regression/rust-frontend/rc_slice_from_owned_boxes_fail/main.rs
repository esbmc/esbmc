use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let v: Rc<[Box<u8>]> = Rc::from(vec![Box::new(x), Box::new(2)]);
    let b: Box<[Box<u8>]> = Box::new([Box::new(3), Box::new(x)]);
    let b: Rc<[Box<u8>]> = Rc::from(b);
    assert!(*v[1] == 2 && *b[0] == 3);
    assert!(*v[0] == x && *b[1] != x);
}
