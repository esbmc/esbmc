fn main() {
    let count = esbmc::any_usize();
    esbmc::assume(count <= 65536);
    println!("{:.*}", count, "abc");
}
