// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

library L {
    event E(uint);
    error Bad();

    function f(uint x) internal returns (uint) {
        if (x == 0) revert Bad();
        emit E(x);
        return x;
    }
}

contract C {
    function test(uint x) public {
        uint y = L.f(x);
        assert(y != 0 && y == x);
    }
}
