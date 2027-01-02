fn count(n: u32) -> u32 {
    esbmc::ensures(|r: &u32| *r == n);
    let mut i = 0;
    for _ in 0..n {
        i += 1;
    }
    i
}

fn main() {
    let n = esbmc::any_u16() as u32;
    assert!(count(n) == n);
}
