// SPDX-License-Identifier: MIT
// #12871: arithmetic is only checked since Solidity 0.8.0.
pragma solidity ^0.7.0 || ^0.8.0;
contract C {
    function f(uint a) public pure { uint b = a + 1; assert(b > a); }
}
