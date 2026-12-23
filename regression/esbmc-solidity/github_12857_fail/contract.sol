// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function shl(uint8 a, uint8 b) internal pure returns (uint256) {
        return a << b;
    }
    function inv(uint8 a) internal pure returns (uint256) { return ~a; }

    function test() public pure {
        assert(inv(0x0f) == 0xf0);
        assert(shl(0x66, 8) == 0x6600);
    }
}
