// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

// #8661: 128 does not fit in an int8.
contract C {
    function f() public pure {
        int16 a = 128;
        int8 b = int8(a);
    }
}
