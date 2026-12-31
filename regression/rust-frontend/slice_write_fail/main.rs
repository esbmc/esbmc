fn set(s: &mut [u8], i: usize, v: u8) {
    s[i] = v;
}

fn main() {
    let mut a = [1u8, 2, 3];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    set(&mut a, i, 9);
    assert!(a[2] != 9);
}
