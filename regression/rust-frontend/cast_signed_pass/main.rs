fn main() {
    let x = esbmc::any_i8();
    esbmc::assume(x == -1);
    assert!(x as u8 == 255);
    assert!(x as i32 == -1);
    assert!(x as u8 as i32 == 255);
    let big = esbmc::any_i32();
    esbmc::assume(big == 300);
    assert!(big as i8 == 44);
    assert!(big as u8 as i8 == 44);
    let w = esbmc::any_u8();
    esbmc::assume(w == 200);
    assert!(w as i8 == -56);
    assert!(-1i8 < 0i8);
}
