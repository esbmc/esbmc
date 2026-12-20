fn fill(s: &mut [u16], v: u16) {
    let mut k = 0;
    while k < s.len() {
        s[k] = v;
        k += 1;
    }
}

fn main() {
    let mut a = [esbmc::any_u16(), esbmc::any_u16(), esbmc::any_u16()];
    let b = a;
    let i = esbmc::any_usize();
    esbmc::assume(i <= 3);
    fill(&mut a[i..], 7);
    let mut k = 0;
    while k < 3 {
        assert!(a[k] == if k < i { b[k] } else { 7 });
        k += 1;
    }
    fill(&mut a[..1], 5);
    assert!(a[0] == 5);
}
