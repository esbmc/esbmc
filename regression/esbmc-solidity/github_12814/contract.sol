// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    enum E { A, B, C }

    function test(uint8 x) public pure {
        bool skip = x > 100 || E(x) == E.B;
        assert(!skip || x > 100 || x == 1);
        E e = E(x);
        assert(x <= 2 && uint(e) == x);
        assert(uint8(e) < 3);
    }
}
