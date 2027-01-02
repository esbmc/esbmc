#[derive(Clone)]
struct Named(u8);

fn main() {
    let x = esbmc::any_u8();
    let mut a = [Named(x), Named(2)];
    let b = a.clone();
    a[0].0 = 7;
    // The clone does not follow the original.
    assert!(b[0].0 == 7);
}
