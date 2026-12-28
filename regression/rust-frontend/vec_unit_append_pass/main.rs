// esbmc#12914: `append` copies no bytes, whatever the length.
struct Wrap((), [(); 2]);
struct Empty;

fn main() {
    let mut v: Vec<()> = Vec::new();
    v.push(());
    let mut w: Vec<()> = Vec::new();
    let n = esbmc::any_usize();
    esbmc::assume(n < usize::MAX);
    // A `()` needs no initialisation.
    unsafe { w.set_len(n) };
    v.append(&mut w);
    assert!(v.len() == n + 1);
    assert!(w.is_empty());
    assert!(v[n] == ());

    let (mut a, mut b) = (Vec::new(), Vec::new());
    a.push(Wrap((), [(); 2]));
    b.push(Wrap((), [(); 2]));
    a.append(&mut b);
    assert!(a.len() == 2 && b.is_empty());

    let (mut c, mut d) = (Vec::new(), Vec::new());
    c.push(Empty);
    d.push(Empty);
    c.append(&mut d);
    assert!(c.len() == 2 && d.is_empty());
}
