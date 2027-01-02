fn fill(values: &mut [u8]) {
    esbmc::ensures(|_: &()| values.is_empty() || values[0] == 1);
    if let [first, rest @ ..] = values {
        *first = 1;
        fill(rest);
    }
}
fn main() {
    fill(&mut [0; 2]);
}
