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

fn main() {
    let x = esbmc::any_u8();
    let a = A(x);
    let b = B(x);
    let pick = esbmc::any_bool();
    let m: *const dyn Mid = if pick { &a as *const A } else { &b as *const B };
    let up: *const dyn Base = m;
    unsafe {
        assert!((*up).id() == if pick { 1 } else { 2 });
        assert!((*m).twice() == if pick { x.wrapping_mul(2) } else { x.wrapping_mul(2).wrapping_add(1) });
    }
}
