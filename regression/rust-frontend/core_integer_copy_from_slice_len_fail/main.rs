fn main() {
    let a = [esbmc::any_u8(); 3];
    let mut b = [0u8; 2];
    b.copy_from_slice(&a);
}
