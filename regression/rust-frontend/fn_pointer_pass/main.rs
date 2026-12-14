struct Op {
    f: fn(u8, u8) -> u8,
    unit: u8,
}

fn add(a: u8, b: u8) -> u8 {
    a.wrapping_add(b)
}

fn max(a: u8, b: u8) -> u8 {
    if a > b {
        a
    } else {
        b
    }
}

fn pick(sum: bool) -> fn(u8, u8) -> u8 {
    if sum {
        add
    } else {
        max
    }
}

fn run(op: &Op, x: u8) -> u8 {
    (op.f)(x, op.unit)
}

fn check(_: ()) {}

fn main() {
    let x = esbmc::any_u8();
    let sum = esbmc::any_bool();
    let op = Op { f: pick(sum), unit: 0 };
    // 0 is the unit of both wrapping addition and max.
    assert!(run(&op, x) == x);
    let f = op.f;
    let r = &f;
    assert!((*r)(x, 1) == if sum { x.wrapping_add(1) } else { max(x, 1) });
    let table: [fn(u8, u8) -> u8; 2] = [add, max];
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    assert!(table[i](0, x) == x);
    let g: fn(()) = check;
    g(());
}
