// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    struct S { uint8 x; uint y; }

    function test() public pure {
        S[] memory m = new S[](2);
        m[1].y = 7;
        assert(m[0].y == 0);
        assert(m[1].y == 7);
    }
}
