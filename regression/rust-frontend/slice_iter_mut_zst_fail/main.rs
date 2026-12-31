#[derive(PartialEq)]
struct Z;

fn main() {
    let mut a = [Z, Z, Z];
    let mut n = 0;
    for z in a.iter_mut().rev() {
        *z = Z;
        n += 1;
    }
    for (z, i) in a.iter().zip([1, 2]) {
        assert!(*z == Z);
        n += i;
    }
    assert!(n == 3);
}
