const NEXT: fn(u8) -> u8 = |x| x.wrapping_add(1);
static TABLE: [fn(u8, u8) -> u8; 2] = [|a, b| a & b, |a, b| a | b];
struct Op {
    run: fn(u8) -> u8,
}
const TWICE: Op = Op {
    run: |x| x.wrapping_mul(2),
};
fn main() {
    let x = esbmc::any_u8();
    assert!(NEXT(x) == x.wrapping_add(1));
    assert!(TABLE[0](x, 0) == 0);
    assert!(TABLE[1](x, 0) == x);
    assert!((TWICE.run)(x) % 2 == 0);
}
