const K: [u8; 3] = [1, 2, 3];
static S: [u8; 3] = [1, 2, 3];

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_i32();
    let a = [1u8, x, 3];
    assert!((a == [1, 2, 3]) == (x == 2));
    assert!((a != [1, 2, 3]) == (x != 2));
    let s = [y, -1, i32::MIN];
    assert!((s == [7, -1, i32::MIN]) == (y == 7));
    let flags = [x > 9, true];
    assert!((flags == [true, true]) == (x > 9));
    let c = [esbmc::any_char(), 'z'];
    assert!((c == ['a', 'z']) == (c[0] == 'a'));
    let empty: [u16; 0] = [];
    assert_eq!(empty, []);
    assert!((a == K) == (x == 2));
    assert!((S == a) == (x == 2));
    assert!(K == S);
    if x == 2 {
        assert_eq!(a, [1, 2, 3]);
    } else {
        assert_ne!(a, [1, 2, 3]);
    }
}
