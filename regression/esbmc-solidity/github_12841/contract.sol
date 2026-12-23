// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

library L {
    enum E { A, B }
}

contract C {
    function test() public pure {
        L.E x = L.E.B;
        assert(uint(x) == 1);
    }
}
