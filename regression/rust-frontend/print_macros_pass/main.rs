fn bump(x: &mut i32) -> i32 {
    let y = *x - 2;
    *x = *x + 5;
    y
}

fn main() {
    let a = esbmc::any_u8();
    let c = esbmc::any_bool();
    let word = "foo";
    println!("Hello, world!");
    print!("a is {}, c is {}, word is {}\n", a, c, word);
    eprintln!("a = {:?}, {:?}", a, word);
    eprint!("{}", 'x');
    println!();
    eprintln!();
    let mut x = 5;
    println!("bump: {}", bump(&mut x));
    assert!(x == 10);
    eprint!("bump: {}", bump(&mut x));
    assert!(x == 15);
    let wide = a as u32 + 1;
    println!("{}", wide);
    assert!(wide >= 1 && wide <= 256);
}
