fn handler() {}

fn main() {
    let address = handler as *const () as usize;
    assert!(address == 0);
}
