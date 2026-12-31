fn main() {
    let mut v = vec![1u32, 2, esbmc::any_u32()];
    let w: Vec<u32> = v.drain(1..).filter(|x| x % 2 == 1).collect();
    assert!(w.len() == 0);
}
