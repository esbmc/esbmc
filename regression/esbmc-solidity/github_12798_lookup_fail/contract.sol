// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {}

contract H {
    function check() public {
        new C();
        new C();
        C c = new C();
        address p = address(c);
        uint256 x = p.balance;
        // Reached: the lookup of a late contract is not cut by the bound.
        assert(x != x);
    }
}
