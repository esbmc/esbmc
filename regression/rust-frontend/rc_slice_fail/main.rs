use std::rc::Rc;

fn main() {
    let v = esbmc::any_u32();
    let a: Rc<[u32]> = Rc::new([1, v, 3]);
    let b = a.clone();
    assert!(Rc::strong_count(&a) == 2);
    drop(a);
    assert!(b.len() == 3 && b[0] == 1 && b[2] == 3);
    assert!(b[1] != 70000);
}
