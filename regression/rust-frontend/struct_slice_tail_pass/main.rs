struct Inner<T: ?Sized> {
    writes: u16,
    tag: u8,
    data: T,
}
struct Outer<T: ?Sized> {
    id: u32,
    kind: u8,
    inner: Inner<T>,
}

fn store(o: &mut Outer<[u32]>, at: usize, to: u32) -> u32 {
    o.id += 1;
    o.inner.writes += 1;
    o.inner.data[at] = to;
    o.inner.data[o.inner.data.len() - 1]
}

fn main() {
    let (at, to) = (esbmc::any_usize(), esbmc::any_u32());
    esbmc::assume(at < 3);
    let inner = Inner { writes: 4, tag: 5, data: [10, 20, 30] };
    let mut a = Outer { id: 7, kind: 9, inner };
    let last = store(&mut a, at, to);
    assert!(last == if at == 2 { to } else { 30 });
    assert!(a.id == 8 && a.kind == 9 && a.inner.writes == 5 && a.inner.tag == 5);
    assert!(a.inner.data[at] == to);
    assert!(at == 0 || a.inner.data[0] == 10);
}
