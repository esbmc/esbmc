use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let flags = vec![Some(true), None];
    let mut words = vec![x; 2];
    words.push(1);
    let shared: Rc<[Option<bool>]> = Rc::new([None, Some(false)]);
    let boxed = Box::new(x);
    assert!(flags[1].is_none());
    assert!(words[1] == *boxed && words[2] == 1);
    assert!(shared[1] == Some(false));
}
