use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let r: Rc<[u8]> = [x, 2].iter().map(|v| v ^ 1).collect();
    assert!(r.len() == 2 && r[1] == 3);
    assert!(r[0] == x ^ 1);
}
