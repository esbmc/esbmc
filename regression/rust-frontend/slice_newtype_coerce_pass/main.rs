trait Storage {
    type Buffer: ?Sized;
}
struct Array<const N: usize>;
struct Slice;
impl<const N: usize> Storage for Array<N> {
    type Buffer = [u16; N];
}
impl Storage for Slice {
    type Buffer = [u16];
}
struct Wrap<S: Storage> {
    buffer: S::Buffer,
}

fn coerce<const N: usize>(w: &mut Wrap<Array<N>>) -> &mut Wrap<Slice> {
    w
}

fn main() {
    let v = esbmc::any_u16();
    let mut w = Wrap::<Array<2>> { buffer: [v, 5] };
    let s = coerce(&mut w);
    assert!(s.buffer.len() == 2 && s.buffer[0] == v);
    s.buffer[1] = v;
    assert!(w.buffer[1] == v);
}
