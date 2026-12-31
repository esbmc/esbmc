// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    bytes1[1] d1;
    bytes2[1] d2;

    function f() internal pure returns (bytes8) {
        bytes4 a = 0x12345678;
        return a;
    }

    constructor() {
        bytes8 r = f();
        assert(r.length == 8);
        d1[0] = 0x01;
        d2 = d1;
        assert(d2[0] == 0x0100);
        assert(r == bytes4(0x12345678));
        assert(r == bytes8(bytes4(0x12345678)));
    }
}
