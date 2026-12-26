#[derive(Clone, Copy)]
union Bits {
    word: u32,
    bytes: [u8; 4],
}

fn main() {
    let v: Vec<Bits> = Vec::with_capacity(1);
    let p = v.as_ptr().cast_mut();
    unsafe {
        // A union needs no initialised byte, but the field read does.
        let all = p.read();
        let copy = all;
        (*p).bytes = [1, 2, 3, 4];
        let word = (*p).word;
        assert!(word == word);
        let _ = copy;
    }
}
