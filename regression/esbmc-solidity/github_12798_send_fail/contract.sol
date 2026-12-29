// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract D {
    receive() external payable {}
}

contract H {
    function check() public payable {
        D d = new D();
        bool ok = payable(address(d)).send(1);
        // The send can succeed, although d is not the static instance of D.
        assert(!ok);
    }
}
