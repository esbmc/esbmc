fn main() {
    let c = esbmc::any_char();
    let f = esbmc::any_bool();
    let a = ['x', c];
    let b = ['x', 'y'];
    let p = [true, f];
    let q = [true, true];
    let (s, t): (&[char], &[char]) = (&a, &b);
    let (u, w): (&[bool], &[bool]) = (&p, &q);
    assert!(s != t || u != w);
}
