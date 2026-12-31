// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    struct S { uint a; }
    uint[] data;

    function f() public view {
        S[7][];
        data.pop;
    }
}

contract D {
    function test() public {
        C c = new C();
        c.f();
        uint n = 1;
        assert(n == 0);
    }
}
