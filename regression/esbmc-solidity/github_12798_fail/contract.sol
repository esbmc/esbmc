// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {}

contract H {
    function check() public {
        C a = new C();
        C b = new C();
        C c = new C();
        // Addresses are distinct but in no particular order.
        assert(uint160(address(a)) < uint160(address(c)) || address(b) == address(c));
    }
}
