fn main() {
    let x = esbmc::any_i32();
    let y = esbmc::any_i32();
    esbmc::assume(x > -1000 && x < 1000);
    esbmc::assume(y > 0 && y < 100);
    let q = x / y;
    let r = x % y;
    assert!(q * y + r == x);
    assert!(r > -y && r < y);
    assert!(x >= 0 || r <= 0);
    let z = esbmc::any_i8();
    esbmc::assume(z == -7);
    assert!(z / 2 == -3);
    assert!(z % 2 == -1);
    assert!(-z == 7);
}
