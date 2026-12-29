// SPDX-License-Identifier: MIT
pragma solidity >=0.8.0;

contract C {
    uint n;
    function get() external view returns (uint) { return n; }
    function test(address a) external {
        require(a != address(this));
        n = 7;
        assert(C(a).get() == 7); // a is another contract
    }
}
