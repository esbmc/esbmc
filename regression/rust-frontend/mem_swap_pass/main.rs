fn main() {
    let (mut x, mut y) = (esbmc::any_u32(), esbmc::any_u32());
    let (x0, y0) = (x, y);
    core::mem::swap(&mut x, &mut y);
    assert!(x == y0 && y == x0);

    let (mut c, mut d) = ('a', 'z');
    core::mem::swap(&mut c, &mut d);
    assert!(c == 'z' && d == 'a');
    let mut unit = ();
    let mut other = ();
    core::mem::swap(&mut unit, &mut other);
}
