fn main() {
    let x = esbmc::any_u32();
    let mut v = vec![1, 2, 3, x];
    let tail = v.split_off(2);
    assert!(v == [1, 2]);
    assert!(tail == [3, x]);
    let all = v.split_off(0);
    assert!(v.is_empty() && all == [1, 2]);
    let mut w = tail;
    assert!(w.split_off(2).is_empty() && w.len() == 2);
}
