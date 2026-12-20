use std::rc::Rc;

fn main() {
    let mut a = Rc::new(1u8);
    let _b = Rc::clone(&a);
    *Rc::make_mut(&mut a) = 2;
}
