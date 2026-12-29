#[derive(Clone, Copy, PartialEq)]
struct Entry {
    key: u16,
    live: bool,
}
fn main() {
    let key = esbmc::any_u16();
    let live = esbmc::any_bool();
    let mut v = vec![None, Some(Entry { key, live })];
    v[0] = v[1].take();
    let p = v.as_ptr();
    assert!(unsafe { (*p.add(1)).is_none() });
    assert!(unsafe { *p } == Some(Entry { key, live }));
}
