fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let [_, rest @ ..] = a;
    assert!(rest[i] == a[i + 1]);
}
