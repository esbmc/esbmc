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

fn main() {
    // The vtables of `Super` come first and in the other order.
    let direct: [&dyn Super; 2] = [&W(3), &S(4)];
    assert!(direct[0].base() == 103 && direct[1].base() == 4);
    let (s, w) = (S(5), W(6));
    let second = esbmc::any_bool();
    let sub: &dyn Sub = if second { &w } else { &s };
    let up: &dyn Super = sub;
    assert!(sub.sub() == if second { 2 } else { 1 });
    assert!(up.base() == if second { 106 } else { 5 });
}
