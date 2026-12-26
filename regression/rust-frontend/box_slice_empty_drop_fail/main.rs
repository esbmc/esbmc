fn main() {
    let empty: Box<[u32]> = Box::new([]);
    let full: Box<[u32]> = Box::new([1, 2]);
    drop(empty);
    std::mem::forget(full);
}
