fn count(values: Vec<u32>) -> usize {
    esbmc::ensures(|r: &usize| *r == 1);
    values.len()
}
fn main() {
    count(vec![1]);
}
