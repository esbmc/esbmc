use std::rc::Rc;

fn main() {
    let a: Rc<str> = Rc::from("ab");
    let p = Rc::into_raw(a);
    unsafe {
        Rc::decrement_strong_count(p);
        drop(Rc::from_raw(p));
    }
}
