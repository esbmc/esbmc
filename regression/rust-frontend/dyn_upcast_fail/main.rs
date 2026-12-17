trait Base {
    fn id(&self) -> u8;
}

trait Mid: Base {
    fn twice(&self) -> u8;
}

struct A(u8);
struct B(u8);

impl Base for A {
    fn id(&self) -> u8 {
        1
    }
}

impl Base for B {
    fn id(&self) -> u8 {
        2
    }
}

impl Mid for A {
    fn twice(&self) -> u8 {
        self.0.wrapping_mul(2)
    }
}

impl Mid for B {
    fn twice(&self) -> u8 {
        self.0.wrapping_add(self.0).wrapping_add(1)
    }
}

fn base_id(b: &dyn Base) -> u8 {
    b.id()
}

fn main() {
    let x = esbmc::any_u8();
    let a = A(x);
    let b = B(x);
    let pick = esbmc::any_bool();
    let m: &dyn Mid = if pick { &a } else { &b };
    let up: &dyn Base = m;
    assert!(up.id() == if pick { 2 } else { 1 });
    assert!(base_id(m) == up.id());
    assert!(m.twice() == if pick { x.wrapping_mul(2) } else { x.wrapping_mul(2).wrapping_add(1) });
}
