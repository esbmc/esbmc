fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x == 1 || x == 12 || x == 3);
    let mut v = vec![20u8, x];
    v.sort_by_cached_key(|n| n.to_string());
    // The keys are text: "3" is greater than "20".
    assert!((v[0] == 20) == (x == 3));
}
