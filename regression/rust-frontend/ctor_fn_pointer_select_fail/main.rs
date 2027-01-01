enum Op {
    Add(i8),
    Sub(i8),
    Set(i8),
}

const OPS: [fn(i8) -> Op; 3] = [Op::Add, Op::Sub, Op::Set];

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let end = match OPS[i](4) {
        Op::Add(n) => 10 + n,
        Op::Sub(n) => 10 - n,
        Op::Set(n) => n,
    };
    // Only the last entry gives 4.
    assert!(end != 4);
}
