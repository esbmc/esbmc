use std::rc::Rc;

fn main() {
    let b = esbmc::any_bool();
    let rc = Rc::new(Some(b));
    let other = rc.clone();
    drop(rc);
    assert!(*other == Some(true));
}
