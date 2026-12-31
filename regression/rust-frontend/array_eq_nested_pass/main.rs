const K: [[u8; 2]; 2] = [[1, 2], [3, 4]];

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let a = [[1, x], [3, y]];
    assert!((a == K) == (x == 2 && y == 4));
    assert!((a != K) == (x != 2 || y != 4));
    assert!((&a == &[[1, 2], [3, 4]]) == (x == 2 && y == 4));
    let deep = [[[1i32, 2], [3, 4]], [[5, 6], [7, i32::from(x) - 9]]];
    assert!((deep == [[[1, 2], [3, 4]], [[5, 6], [7, -8]]]) == (x == 1));
    let flags = [[x > 9, true], [false, y > 9]];
    assert!((flags == [[true, true], [false, true]]) == (x > 9 && y > 9));
    let chars = [['a'], [x as char]];
    assert!((chars == [['a'], ['b']]) == (x == b'b'));
    let no_rows: [[u8; 2]; 0] = [];
    let no_columns: [[u8; 0]; 2] = [[], []];
    assert!(no_rows == [[0; 2]; 0]);
    assert!(no_columns == [[0; 0]; 2]);
    if x == 2 && y == 4 {
        assert_eq!(a, K);
    } else {
        assert_ne!(a, K);
    }
}
