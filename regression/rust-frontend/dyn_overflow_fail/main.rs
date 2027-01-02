trait Op {
    fn apply(&self, x: u8) -> u8;
}

struct Add {
    k: u8,
}

struct Keep;

impl Op for Add {
    fn apply(&self, x: u8) -> u8 {
        x + self.k
    }
}

impl Op for Keep {
    fn apply(&self, x: u8) -> u8 {
        x
    }
}

fn run(op: &dyn Op, x: u8) -> u8 {
    op.apply(x)
}

fn main() {
    let x = esbmc::any_u8();
    let a = Add { k: 10 };
    let pick = esbmc::any_bool();
    let op: &dyn Op = if pick { &a } else { &Keep };
    assert!(run(op, x) >= x);
}
