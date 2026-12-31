fn main() {
    let a = 300u16;
    let b = 7u16;
    let arr = [&a, &b];
    let r = &arr;
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    let p = r[i];
    assert!(*p > 7);
}
