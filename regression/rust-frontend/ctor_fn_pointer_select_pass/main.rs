#[derive(Clone, Copy)]
enum Op {
    Add(i8),
    Sub(i8),
    Set(i8),
}

const OPS: [fn(i8) -> Op; 3] = [Op::Add, Op::Sub, Op::Set];

fn run(op: Op, start: i8) -> i8 {
    match op {
        Op::Add(n) => start.wrapping_add(n),
        Op::Sub(n) => start.wrapping_sub(n),
        Op::Set(n) => n,
    }
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let n = esbmc::any_i8();
    let end = run(OPS[i](n), 10);
    if i == 0 {
        assert!(end == 10i8.wrapping_add(n));
    } else if i == 1 {
        assert!(end.wrapping_add(n) == 10);
    } else {
        assert!(end == n);
    }
}
