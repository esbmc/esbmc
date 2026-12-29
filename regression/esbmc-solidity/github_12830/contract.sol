// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function f() internal pure returns (uint256) { return uint256(uint8(1)); }
    function g() internal pure returns (uint256) { return 5 wei; }
    function h() internal pure returns (bytes4) { return 0xcafecafe; }

    function test() public returns (uint256) {
        uint x = address(1).balance;
        (bool s, ) = address(1).call("");
        assert(f() == 1 && g() == 5);
        assert(h() == 0xcafecafe);
        return s ? x : 0;
    }
}
