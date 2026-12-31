#[derive(Clone, Copy)]
struct Entry {
    empty: [u32; 0],
    count: Option<u32>,
    letter: Option<char>,
    pair: (u8, u16),
}

fn main() {
    let v: Vec<Entry> = Vec::with_capacity(2);
    let p = v.as_ptr().cast_mut();
    let entry = Entry {
        empty: [],
        count: None,
        letter: None,
        pair: (1, 2),
    };
    unsafe {
        p.add(1).write(entry);
        // Neither the payloads nor the padding hold data.
        let x = p.add(1).read();
        assert!(x.empty.len() == 0 && x.count.is_none());
        assert!(x.letter.is_none() && x.pair.1 == 2);
    }
}
