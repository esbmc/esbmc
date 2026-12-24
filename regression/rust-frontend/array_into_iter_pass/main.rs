fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();

    let n = esbmc::any_usize();
    esbmc::assume(n < 8);
    let mut sum = 0;
    for o in [0, n] {
        sum += o;
    }
    assert!(sum == n);

    let mut it = [a, b, c].into_iter();
    assert!(it.len() == 3);
    assert!(it.next() == Some(a));
    assert!(it.len() == 2);
    assert!(it.next_back() == Some(c));
    assert!(it.next() == Some(b));
    assert!(it.next().is_none());
    assert!(it.len() == 0);

    let total = [a as u32, b as u32, c as u32]
        .into_iter()
        .fold(0u32, |x, y| x + y);
    assert!(total == a as u32 + b as u32 + c as u32);

    let mut count = 0;
    for _ in [a, b, c] {
        count += 1;
    }
    assert!(count == 3);
}
