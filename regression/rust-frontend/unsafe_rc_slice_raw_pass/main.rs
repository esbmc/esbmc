use std::rc::{Rc, Weak};

fn main() {
    let x = esbmc::any_u16();
    let a: Rc<[u16]> = Rc::from(vec![x, 1, 2]);
    let p = Rc::into_raw(a);
    let a = unsafe {
        Rc::increment_strong_count(p);
        Rc::from_raw(p)
    };
    assert!(Rc::strong_count(&a) == 2 && a.len() == 3 && a[0] == x);
    unsafe { Rc::decrement_strong_count(p) };
    let w = unsafe { Weak::from_raw(Weak::into_raw(Rc::downgrade(&a))) };
    assert!(Rc::strong_count(&a) == 1 && Rc::weak_count(&a) == 1);
    drop(a);
    assert!(w.upgrade().is_none());

    let s: Rc<str> = Rc::from("abc");
    let s = unsafe { Rc::from_raw(Rc::into_raw(s)) };
    assert!(&*s == "abc" && Rc::strong_count(&s) == 1);
    let empty: Rc<[u16]> = Rc::from([]);
    let empty = unsafe { Rc::from_raw(Rc::into_raw(empty)) };
    assert!(empty.is_empty());
}
