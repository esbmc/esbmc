// The key is computed once per element, and not at all for fewer than two.
fn sort(v: &mut [u8]) -> u32 {
    let mut calls = 0u32;
    v.sort_by_cached_key(|x| {
        calls += 1;
        *x
    });
    calls
}
fn main() {
    let x = esbmc::any_u8();
    assert!(sort(&mut []) == 0);
    assert!(sort(&mut [x]) == 0);
    assert!(sort(&mut [x, 7]) == 2);
    assert!(sort(&mut [5, x, 3]) == 3);
}
