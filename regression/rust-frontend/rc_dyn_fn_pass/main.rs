use std::rc::Rc;

fn adder(by: u8) -> Rc<dyn Fn(u8) -> u8> {
    if by == 0 {
        Rc::new(|x| x)
    } else {
        Rc::new(move |x: u8| x.wrapping_add(by))
    }
}

fn main() {
    let by = esbmc::any_u8();
    let f = adder(by);
    let g = f.clone();
    assert!(f(g(1)) == by.wrapping_mul(2).wrapping_add(1));
}
