// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint n;

    function s() internal returns (uint8) { n++; return 1; }

    function test(bool b) public {
        n = 0;
        bool r = b && bytes1(s()) == 0x01;
        assert(r == b);
        bool t = b || [s(), uint8(2)][0] == 1;
        assert(t);
        assert(n == 2);
    }
}
