// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// The struct in storage keeps the value it had when it was copied
contract C {
    struct S {
        uint256 p;
        uint8[2] b;
    }
    S s;

    function test() public {
        S memory d;
        s = d;
        d.b[0] = 9;
        assert(s.b[0] == 9);
    }
}
