fn main() {
    let boxes: Vec<Box<u8>> = [esbmc::any_u8(), 2].into_iter().map(Box::new).collect();
    assert!(*boxes[0] == *boxes[1]);
}
