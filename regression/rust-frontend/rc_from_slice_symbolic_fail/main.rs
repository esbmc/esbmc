use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let n = esbmc::any_usize();
    esbmc::assume(n <= 2);
    let s = [1, x];
    let r: Rc<[u8]> = Rc::from(&s[..n]);
    assert!(r.len() == n);
    assert!(n < 1 || r[1] == x);
}
