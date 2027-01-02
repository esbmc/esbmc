// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function gasleft() internal pure returns (uint256) { return 0; }

    function test() public pure {
        assert(gasleft() == 0);
        assert(gasleft() == 1);
    }
}
