#[derive(Copy, Clone)]
enum Part<'a> {
    Zero(usize),
    Copy(&'a [u8]),
}
fn main() {
    let a = [esbmc::any_u8(); 4];
    let mut parts = [Part::Zero(0); 2];
    parts[1] = Part::Copy(&a);
    let r = &parts[..];
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    if let Part::Copy(c) = r[i] {
        assert!(c[0] == a[0]);
    }
}
