fn sum(s: &[u32]) -> u32 {
    let mut t = 0;
    let mut k = 0;
    while k < s.len() {
        t += s[k];
        k += 1;
    }
    t
}

fn main() {
    let a = [10u32, 20, 30, 40];
    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i <= j && j <= 4);
    let s = &a[i..j];
    assert!(s.len() == j - i);
    if i < j {
        assert!(s[0] == a[i] && s[s.len() - 1] == a[j - 1]);
    }
    assert!(a[i..].len() == 4 - i && a[..j].len() == j);
    assert!(sum(&a[1..]) == 90);
    assert!(sum(&a[..2]) == 30);
    assert!(sum(&a[..]) == 100);
    assert!(sum(&a[1..=2]) == 50);
    assert!(sum(&a[..=0]) == 10);
    let t = &a[1..];
    assert!(t[1..3][1] == 40);
}
