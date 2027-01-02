struct S<T: ?Sized> {
    head: u8,
    data: T,
}

fn get(s: &S<[u16]>, at: usize) -> u16 {
    s.data[at] + s.head as u16
}

fn main() {
    let at = esbmc::any_usize();
    esbmc::assume(at <= 3);
    let s = S { head: 1, data: [4, 5, 6] };
    assert!(get(&s, at) > 4);
}
