use std::rc::Rc;

type Pick = for<'a> fn(&'a [u8], &'a [u8]) -> &'a [u8];

fn longest<'a>(a: &'a [u8], b: &'a [u8]) -> &'a [u8] {
    if a.len() < b.len() {
        b
    } else {
        a
    }
}
fn first<'a>(a: &'a [u8], _: &'a [u8]) -> &'a [u8] {
    a
}

fn main() {
    let x = [esbmc::any_u8(), 1, 2];
    let shared: Rc<dyn for<'a> Fn(&'a [u8], &'a [u8]) -> &'a [u8]> = Rc::new(longest as Pick);
    let other = Rc::clone(&shared);
    assert!(other(&x[1..], &x)[0] == x[0]);
    // A reference to a pointer calls through both.
    let f: Pick = first;
    let nested: &dyn for<'a> Fn(&'a [u8], &'a [u8]) -> &'a [u8] = &&f;
    assert!(nested(&x[1..], &x).len() == 2);
}
