// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// A storage reference still refers to an element that is written back
contract C {
    struct S {
        uint256 p;
        uint8[2] b;
    }
    S s;
    S[] list;

    function test() public {
        s.b = [uint8(1), 2];
        list.push(s);
        S storage r = list[0];
        S memory d = r;
        list[0] = d;
        r.b[1] = 9;
        assert(list[0].b[1] == 2);
    }
}
