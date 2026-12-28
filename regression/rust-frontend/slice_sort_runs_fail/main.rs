// More than 4096 elements: driftsort keeps the sorted run of the last 64 only
// if its approximate square root of the length is at most 64, and the number of
// comparisons shows it.
fn main() {
    let mut v = [0u8; 4097];
    let mut i = 4033;
    while i < 4097 {
        v[i] = 1;
        i += 1;
    }
    v[4032] = 2;
    let mut calls = 0u32;
    v.sort_by(|a, b| {
        calls += 1;
        a.cmp(b)
    });
    assert!(calls != 4161);
}
