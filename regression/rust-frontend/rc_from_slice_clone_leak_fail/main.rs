use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let s = [Box::new(x), Box::new(2)];
    let r: Rc<[Box<u8>]> = Rc::from(&s[..]);
    drop(s);
    assert!(*r[0] == x && *r[1] == 2);
    std::mem::forget(r);
}
