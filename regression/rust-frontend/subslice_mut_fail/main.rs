fn bump_tail(s: &mut [u8]) {
    if let [_, rest @ ..] = s {
        if let [x, ..] = rest {
            *x = 9;
        }
    }
}

fn main() {
    let mut a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut e = [esbmc::any_u8()];
    let s: &mut [u8] = if esbmc::any_bool() { &mut a } else { &mut e };
    bump_tail(s);
    assert!(s[1] == 9);
}
