fn main() {
    let a = esbmc::any_u8();
    let one = [a];
    assert!(std::str::from_utf8(&one).is_ok() == (a < 0x80));

    let tail = [0xC3u8, a];
    assert!(std::str::from_utf8(&tail).is_ok() == (a >= 0x80 && a <= 0xBF));

    let euro = [0xE2u8, 0x82, 0xAC];
    assert!(std::str::from_utf8(&euro).unwrap().len() == 3);
    let surrogate = [0xEDu8, 0xA0, 0x80];
    assert!(std::str::from_utf8(&surrogate).is_err());
    let too_large = [0xF4u8, 0x90, 0x80, 0x80];
    assert!(std::str::from_utf8(&too_large).is_err());

    let cut = [0x61u8, 0xC3];
    let e = std::str::from_utf8(&cut).unwrap_err();
    assert!(e.valid_up_to() == 1);
    assert!(e.error_len().is_none());
    let bad = [0x61u8, 0xFF, 0x62];
    let e = std::str::from_utf8(&bad).unwrap_err();
    assert!(e.valid_up_to() == 1);
    assert!(e.error_len() == Some(1));
}
