fn total(values: Vec<u32>) -> u32 {
    esbmc::ensures(|r: &u32| *r >= values[0]);
    values[0]
}
fn main() {
    total(vec![1]);
}
