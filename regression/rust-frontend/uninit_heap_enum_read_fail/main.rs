#[derive(Clone, Copy)]
struct Entry {
    count: Option<u32>,
    pair: (u8, u16),
}

fn main() {
    let v: Vec<Entry> = Vec::with_capacity(2);
    let p = v.as_ptr().cast_mut();
    unsafe {
        (*p).count = None;
        (*p).pair.0 = 1;
        // `pair.1` was never written.
        let x = p.read();
        assert!(x.count.is_none());
    }
}
