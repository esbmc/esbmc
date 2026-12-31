fn main() {
    let x = Box::new(1u32);
    let p = &raw const x;
    assert!(unsafe { **p } == 1);
}
