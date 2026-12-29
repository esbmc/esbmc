fn bump_tail(s: &mut [u8]) {
    if let [_, rest @ ..] = s {
        if let [x, ..] = rest {
            *x = 9;
        }
    }
}

fn main() {
    let mut a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let b = a;
    bump_tail(&mut a);
    assert!(a[0] == b[0] && a[1] == 9 && a[2] == b[2]);
}
