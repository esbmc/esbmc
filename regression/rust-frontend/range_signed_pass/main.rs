fn main() {
    let n = esbmc::any_i8();
    esbmc::assume(n >= -4 && n <= 3);
    let mut count: u8 = 0;
    let mut sum: i32 = 0;
    for i in -3..n {
        sum += i as i32;
        count += 1;
    }
    let expected = if n > -3 { (n + 3) as u8 } else { 0 };
    assert!(count == expected);
    assert!(n > -3 || sum == 0);
}
