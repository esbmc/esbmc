fn bump(x: &mut i32) -> i32 {
    let y = *x - 2;
    *x = *x + 5;
    y
}

fn main() {
    let mut x = 5;
    println!("bump: {}", bump(&mut x));
    assert!(x == 5);
}
