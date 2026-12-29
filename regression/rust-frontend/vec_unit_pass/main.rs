// esbmc#12758: a `()` is written and read through the vector's dangling pointer.
struct Wrap(());
struct Two((), ());

fn main() {
    let mut v: Vec<()> = Vec::new();
    assert!(v.capacity() == usize::MAX);
    v.push(());
    if esbmc::any_bool() {
        v.push(());
    }
    let n = v.len();
    assert!(n == 1 || n == 2);
    v[0] = ();
    assert!(v[n - 1] == ());
    assert!(v.pop() == Some(()));
    assert!(v.pop().is_some() == (n == 2));
    assert!(v.is_empty());

    let mut w: Vec<Wrap> = Vec::new();
    w.push(Wrap(()));
    assert!(w.pop().is_some_and(|x| x.0 == ()));
    let mut t: Vec<((), [(); 2])> = Vec::new();
    t.push(((), [(); 2]));
    assert!(t.pop().is_some());
    let mut f: Vec<Two> = Vec::new();
    f.push(Two((), ()));
    f[0].0 = ();
    assert!((&f[0]).1 == ());
    let mut never: Vec<((), std::convert::Infallible)> = Vec::new();
    assert!(never.pop().is_none());
}
