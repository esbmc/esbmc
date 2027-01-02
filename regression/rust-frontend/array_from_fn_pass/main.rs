fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();

    let mut calls = [9usize; 3];
    let mut n = 0;
    let a: [u8; 3] = std::array::from_fn(|i| {
        calls[n] = i;
        n += 1;
        x ^ i as u8
    });
    assert!(a[0] == x && a[1] == x ^ 1 && a[2] == x ^ 2);
    assert!(n == 3 && calls[0] == 0 && calls[1] == 1 && calls[2] == 2);

    let grid: [[u8; 2]; 2] =
        std::array::from_fn(|i| std::array::from_fn(|j| y.wrapping_add((2 * i + j) as u8)));
    assert!(grid[1][0] == y.wrapping_add(2));
    assert!(grid[0][1] == y.wrapping_add(1));

    let options: [Option<u8>; 2] = std::array::from_fn(|i| if i == 0 { None } else { Some(y) });
    assert!(options[0].is_none());
    assert!(options[1] == Some(y));

    let refs: [&u8; 2] = std::array::from_fn(|i| if i == 0 { &y } else { &x });
    assert!(*refs[0] == y && *refs[1] == x);

    let empty: [u32; 0] = std::array::from_fn(|i| i as u32);
    assert!(empty.is_empty());
}
