use std::rc::Rc;

fn main() {
    let x = esbmc::any_u16();
    let v: Rc<[u16]> = Rc::from(vec![x, 7]);
    let b: Rc<[u16]> = Rc::from(Box::<[u16]>::from([7, x]));
    let a: Rc<[u16]> = Rc::from([x, 7]);
    assert!(v.len() == 2 && b.len() == 2);
    assert!(v[0] == b[1] && v[1] == b[0]);
    assert!(a[0] != v[0]);
}
