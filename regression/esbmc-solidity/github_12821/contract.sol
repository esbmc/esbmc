// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    bytes data;

    function d() internal pure returns (bytes memory) { return "abc"; }

    function test() public {
        data = d();
        bytes memory x = d();
        assert(data.length == 3);
        assert(x[1] == "b");
    }
}
