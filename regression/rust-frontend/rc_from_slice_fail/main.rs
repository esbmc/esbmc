use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let s = [x, 7, 9];
    let a: Rc<[u32]> = Rc::from(&s[..]);
    let b = a.clone();
    assert!(Rc::strong_count(&a) == 2);
    drop(a);
    assert!(b.len() == 3 && b[1] == 7 && b[2] == 9);
    assert!(b[0] != x);
}
