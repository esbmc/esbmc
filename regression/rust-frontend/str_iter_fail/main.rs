fn main() {
    let s = "aé€";
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let mut k = 0;
    for c in s.chars() {
        if k == i {
            assert!(c != 'é', "the second char decodes from two bytes");
        }
        k += 1;
    }
}
