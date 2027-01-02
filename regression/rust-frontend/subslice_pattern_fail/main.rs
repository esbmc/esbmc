fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let b = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let s: &[u8] = if esbmc::any_bool() { &a } else { &b };
    if let [_, mid @ .., _] = s {
        assert!(mid.len() + 1 == s.len());
    }
}
