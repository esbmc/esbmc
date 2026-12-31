trait Super {
    fn base(&self) -> u8;
}
trait Sub: Super {
    fn sub(&self) -> u8;
}
struct S(u8);
struct W(u32);
impl Super for S {
    fn base(&self) -> u8 {
        self.0
    }
}
impl Super for W {
    fn base(&self) -> u8 {
        self.0 as u8 + 100
    }
}
impl Sub for S {
    fn sub(&self) -> u8 {
        1
    }
}
impl Sub for W {
    fn sub(&self) -> u8 {
        2
    }
}

use std::rc::Rc;

fn main() {
    let direct: [Rc<dyn Super>; 2] = [Rc::new(W(3)), Rc::new(S(4))];
    assert!(direct[0].base() == 103 && direct[1].base() == 4);
    let sub: Rc<dyn Sub> = if esbmc::any_bool() {
        Rc::new(W(6))
    } else {
        Rc::new(S(5))
    };
    let kind = sub.sub();
    let up: Rc<dyn Super> = sub;
    assert!(up.base() == if kind == 2 { 106 } else { 5 });
}
