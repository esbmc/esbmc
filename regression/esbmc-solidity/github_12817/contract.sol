// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    constructor() {
        bytes2 a = "a";
        bytes2 b = "b";
        bytes1 c = 0x61;
        assert(a < b);
        assert(b > c);
        assert(a <= c && a >= c);
        assert(!(b < a));
    }
}
