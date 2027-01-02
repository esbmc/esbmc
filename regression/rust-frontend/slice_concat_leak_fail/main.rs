fn main() {
    let parts = [vec![Box::new(1u8)], vec![Box::new(2)]];
    std::mem::forget(parts.concat());
}
