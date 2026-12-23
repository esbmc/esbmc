// Only the last element is odd: a loop that stops early misses it.
fn main() {
    let a = esbmc::any_u8();
    let v = vec![2, 4, a];
    for x in &v {
        assert!(x % 2 == 0);
    }
}
