// The A arm returns v after the upcast, not v + 1.
trait Base {
    fn b(&self) -> u8;
}

trait Sub: Base {
    fn s(&self) -> u8;
}

struct A(u8);
struct B(u8);

impl Base for A {
    fn b(&self) -> u8 {
        self.0
    }
}

impl Base for B {
    fn b(&self) -> u8 {
        self.0 + 1
    }
}

impl Sub for A {
    fn s(&self) -> u8 {
        0
    }
}

impl Sub for B {
    fn s(&self) -> u8 {
        1
    }
}

fn base(x: Box<dyn Base>) -> u8 {
    x.b()
}

fn main() {
    let v = esbmc::any_u8();
    esbmc::assume(v < 100);
    let pick = esbmc::any_bool();
    let sub: Box<dyn Sub> = if pick { Box::new(A(v)) } else { Box::new(B(v)) };
    let s = sub.s();
    let up: Box<dyn Base> = sub;
    let got = base(up);
    if pick {
        assert!(s == 0 && got == v + 1);
    } else {
        assert!(s == 1 && got == v + 1);
    }
}
