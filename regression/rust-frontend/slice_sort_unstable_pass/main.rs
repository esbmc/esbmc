fn main() {
    let a = [esbmc::any_i8(), esbmc::any_i8(), esbmc::any_i8()];
    let mut v = a;
    v.sort_unstable();
    assert!(v[0] <= v[1] && v[1] <= v[2]);
    let mut i = 0;
    while i < 3 {
        let x = a[i];
        assert!(a.iter().filter(|y| **y == x).count() == v.iter().filter(|y| **y == x).count());
        i += 1;
    }
}
