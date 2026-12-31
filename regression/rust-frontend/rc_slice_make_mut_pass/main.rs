use std::rc::Rc;

fn main() {
    let x = esbmc::any_i64();
    let mut a: Rc<[i64]> = Rc::from(&[1i64, 2][..]);
    let b = a.clone();
    Rc::make_mut(&mut a)[1] = x;
    assert!(a[0] == 1 && a[1] == x);
    assert!(b[1] == 2);
}
