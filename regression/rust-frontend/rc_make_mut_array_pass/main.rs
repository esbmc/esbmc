use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let mut a = Rc::new([x, 7]);
    let b = a.clone();
    Rc::make_mut(&mut a)[1] = 8;
    assert!(a[0] == x && a[1] == 8);
    assert!(b[0] == x && b[1] == 7);
}
