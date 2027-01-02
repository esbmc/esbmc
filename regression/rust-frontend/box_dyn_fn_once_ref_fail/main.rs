fn takes_dyn_fun(fun: Box<dyn FnOnce() -> u32>) -> u32 {
    fun()
}

fn five() -> u32 {
    5
}

fn main() {
    assert!(takes_dyn_fun(Box::new(&five)) == 6);
}
