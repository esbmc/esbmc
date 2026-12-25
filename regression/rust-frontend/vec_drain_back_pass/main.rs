fn main() {
    let a = esbmc::any_u32();
    let mut v = vec![1u32, 2, a, 4];
    {
        let mut it = v.drain(..3);
        assert!(it.next_back() == Some(a));
        assert!(it.next() == Some(1));
        assert!(it.size_hint() == (1, Some(1)));
    }
    assert!(v.len() == 1 && v[0] == 4);
}
