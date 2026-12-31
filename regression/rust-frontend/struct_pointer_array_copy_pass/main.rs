struct W<'a> {
    p: [&'a u8; 2],
    n: u8,
}
fn get<'a>(t: &[[&'a u8; 2]; 2], i: usize) -> W<'a> {
    let w = W { p: t[i], n: 0 };
    w
}
fn main() {
    let a = 1u8;
    let b = 2u8;
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    let r = get(&[[&a, &b], [&b, &a]], i);
    assert!(*r.p[0] + *r.p[1] == 3 && r.n == 0);
}
