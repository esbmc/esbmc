fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let [x, y @ .., z] = a;
    assert!(x == a[0] && z == a[3]);
    assert!(y.len() == 2 && y[0] == a[1] && y[1] == a[2]);
    let [prefix @ .., _] = a;
    assert!(prefix[0] == a[0] && prefix[1] == a[1] && prefix[2] == a[2]);
    let [[_, inner @ ..], _] = [[a[0], a[1], a[2]], [a[3]; 3]];
    assert!(inner[0] == a[1] && inner[1] == a[2]);
    let [_, _, _, _, empty @ ..] = a;
    assert!(empty.len() == 0);
    let [all @ ..] = a;
    assert!(all[3] == a[3]);
}
