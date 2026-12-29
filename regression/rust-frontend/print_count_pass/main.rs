fn main() {
    let count = usize::from(esbmc::any_u16());
    // The largest width and precision are 65535.
    println!("{:.*}", count, "abc");
    println!("{:1$}|{0:.1$}", 1.5, count);
}
