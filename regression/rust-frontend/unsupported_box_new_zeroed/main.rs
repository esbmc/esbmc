fn main() {
    let b = Box::<u32>::new_zeroed();
    std::mem::drop(b);
}
