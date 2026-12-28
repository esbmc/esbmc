// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    struct S { uint x; }

    function test() public pure {
        S[2] memory d;
        d[1].x = 4;
        assert(d[0].x == 0);
        assert(d[1].x == 4);
    }
}
