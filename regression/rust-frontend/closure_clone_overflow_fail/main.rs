fn main() {
    let limit = Box::new(esbmc::any_u8());
    let add = move |y: u8| *limit + y;
    let copy = add.clone();
    copy(1);
}
